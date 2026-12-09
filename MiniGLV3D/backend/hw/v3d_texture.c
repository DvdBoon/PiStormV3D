/*
 * (C) 2025-2026 Dennis van der Boon
 */

/*
 * V3DTexture's alloc/upload/emit-state implementation: tiling layout, the
 * mip chain, the texture shader/sampler state records, and the renaming and
 * parking of texture memory that a binned draw may still name.
 * v3d_texture_alloc/v3d_texture_upload_rgba8 follow the texture setup of
 * the author's earlier rpiv3d.library (v3d_mem_alloc with +256 slack,
 * V3D_ALIGN_UP to 256, v3d_store_tiled_image); the tiling-format choice is
 * MESA's, below, not rpiv3d.library's "width > 128 -> XOR" rule.
 *
 * v3d_texture_convert_row is ported from rpiv3d.library's
 * ConvertTexRow (W3D_* format constants swapped for this file's
 * backend-local V3D_SRCFMT_* -- backend/ must not depend on Warp3D
 * types, same reasoning v3d_texture.h's own comments give for not
 * depending on GL_* types). Pure data transform, no CL/hardware-struct
 * risk.
 */

#include <exec/execbase.h>
#include <proto/exec.h>

#include "../include/v3d_texture.h"
#include "../include/v3d_context.h"
#include "../include/v3d_clbuf.h"
#include "../include/v3d_commands.h"
#include "v3d_hw.h"
#include "v3d_debug.h"

/*
 * TILING FORMAT. V3D does NOT always use full UIF tiling. MESA's
 * slice-tiling decision (v3dv_image.c's v3d_setup_plane_slices,
 * broadcom/vulkan) gives a non-MSAA image a DIFFERENT addressing scheme
 * entirely below certain width thresholds:
 *   - width <= utile_w OR height <= utile_h  -> LINEARTILE
 *   - width <= uif_block_w (1 UIF block)     -> UBLINEAR, 1 column
 *   - width <= 2*uif_block_w (2 UIF blocks)  -> UBLINEAR, 2 columns
 *   - otherwise                              -> full UIF (XOR/NO_XOR)
 * For RGBA8, uif_block_w = utile_w*2 = 8. v3d_get_uif_pixel_offset's
 * macroblock math is the wrong address function for an image below these
 * width thresholds, scattering texel bytes to the wrong offsets regardless
 * of how much buffer padding surrounds them. v3d_move_tiled_image (v3d_hw.c)
 * has dispatch cases and address functions for LINEARTILE/UBLINEAR_1/
 * UBLINEAR_2 (v3d_get_lt_pixel_offset/
 * v3d_get_ublinear_1_column_pixel_offset/
 * v3d_get_ublinear_2_column_pixel_offset).
 * v3d_texture_level_layout picks the format (stored on the V3DTexture
 * object so v3d_texture_upload_rgba8/_subimage and v3d_texture_emit_state
 * -- called separately, later -- all agree on what was actually used) and
 * pads according to THAT format's own alignment rule, matching MESA's own
 * `align(level_width, X)` calls (each case aligns to a different value,
 * not always 4*mb_width).
 */
/* V3D_UIFCFG_PAGE_SIZE=4096, V3D_UIFCFG_BANKS=8 -- "tunable parameters in
 * the HW design, but all V3D implementations agree" (MESA's own comment,
 * v3dv_limits.h) -- safe to hardcode, not device-specific.
 * V3D_UIFBLOCK_ROW_SIZE = 4 * (4 * 64) = 1024.
 * PAGE_CACHE_UB_ROWS = (4096*8)/1024 = 32.
 * PAGE_UB_ROWS = 4096/1024 = 4; PAGE_UB_ROWS_TIMES_1_5 = (4*3)>>1 = 6.
 * PAGE_CACHE_MINUS_1_5_UB_ROWS = 32-6 = 26. */
#define V3D_PAGE_CACHE_UB_ROWS 32
#define V3D_PAGE_UB_ROWS_TIMES_1_5 6
#define V3D_PAGE_CACHE_MINUS_1_5_UB_ROWS 26

/* The page size the three constants above are DERIVED from, named rather than
 * left as a bare 4096 at its use sites (MESA's V3D_UIFCFG_PAGE_SIZE). The
 * derived values stay written out by hand above; PAGE_CACHE_UB_ROWS must keep
 * the *8 banks factor -- 4096/1024 = 4 instead of 32 changes the XOR decision
 * for 32x32, 64x64 and 128x128 textures. This constant exists so the
 * mip-chain code below does not repeat the same bare literal. */
#define V3D_UIFCFG_PAGE_SIZE 4096

/* Ported byte-for-byte from MESA's v3d_get_ub_pad (broadcom/vulkan/
 * v3dv_image.c). XOR is a rare special case for TALL textures whose padded
 * height lands exactly on a page-cache-block boundary (the rule in
 * v3d_texture_level_layout), not a width threshold at all. Picking XOR for
 * e.g. a 320x24 texture (only 3 UIF-block rows tall) makes
 * v3d_get_uif_pixel_offset's `mb_y ^= 0x10` (v3d_hw.c) jump mb_id far
 * outside the allocated buffer (mb_base_addr=46848 for a 30976-byte
 * allocation) and corrupts the heap. */
static v3d_u32 v3d_get_ub_pad(v3d_u32 uif_block_h, v3d_u32 height)
{
    v3d_u32 height_ub = height / uif_block_h;
    v3d_u32 height_offset_in_pc = height_ub % V3D_PAGE_CACHE_UB_ROWS;

    /* Perfectly aligned for UIF-XOR already -- no pad needed. */
    if (height_offset_in_pc == 0)
        return 0;

    if (height_offset_in_pc < V3D_PAGE_UB_ROWS_TIMES_1_5)
    {
        /* Fits entirely in the page cache -- don't pad. */
        if (height_ub < V3D_PAGE_CACHE_UB_ROWS)
            return 0;

        return V3D_PAGE_UB_ROWS_TIMES_1_5 - height_offset_in_pc;
    }

    /* Close to page-cache-size aligned -- round up and rely on XOR. */
    if (height_offset_in_pc > V3D_PAGE_CACHE_MINUS_1_5_UB_ROWS)
        return V3D_PAGE_CACHE_UB_ROWS - height_offset_in_pc;

    /* Far enough away (top and bottom) to not need any padding. */
    return 0;
}

/* MESA's u_minify: a mip level's dimension never drops below 1. */
static v3d_u32 v3d_minify(v3d_u32 value, v3d_u32 level)
{
    v3d_u32 v = value >> level;
    return v ? v : 1;
}

/* util_next_power_of_two. Loop rather than a bit trick: this runs a handful of
 * times per texture upload, never per pixel, and the loop is obviously correct
 * on a 32-bit target without needing a clz. */
static v3d_u32 v3d_next_pot(v3d_u32 v)
{
    v3d_u32 p = 1;
    while (p < v) p <<= 1;
    return p;
}

/*
 * Decides one mip level's tiling format and padded dimensions.
 *
 * v3d_texture_alloc uses it for level 0 and v3d_texture_alloc_mipchain for
 * every level, so the mip chain cannot drift from level 0's decision. MESA
 * applies exactly this chain per level in v3d_setup_slices (v3d_resource.c)
 * -- a 256x256 UIF_XOR base legitimately ends with LINEARTILE tail levels,
 * because each level re-decides on its own dimensions.
 */
static void v3d_texture_level_layout(v3d_u32 level_w, v3d_u32 level_h,
                                     v3d_u32 utile_w, v3d_u32 utile_h,
                                     enum v3d_memory_format* out_format,
                                     v3d_u32* out_padded_w, v3d_u32* out_padded_h,
                                     v3d_u32* out_ub_pad)
{
    v3d_u32 mb_width = utile_w * 2;
    v3d_u32 mb_height = utile_h * 2;

    *out_ub_pad = 0;

    if (level_w <= utile_w || level_h <= utile_h)
    {
        *out_format = V3D_MEMORY_FORMAT_LINEARTILE;
        *out_padded_w = V3D_ALIGN(level_w, utile_w);
        *out_padded_h = V3D_ALIGN(level_h, utile_h);
    }
    else if (level_w <= mb_width)
    {
        *out_format = V3D_MEMORY_FORMAT_UB_LINEAR_1_UIF_BLOCK_WIDE;
        *out_padded_w = V3D_ALIGN(level_w, mb_width);
        *out_padded_h = V3D_ALIGN(level_h, mb_height);
    }
    else if (level_w <= 2 * mb_width)
    {
        *out_format = V3D_MEMORY_FORMAT_UB_LINEAR_2_UIF_BLOCKS_WIDE;
        *out_padded_w = V3D_ALIGN(level_w, 2 * mb_width);
        *out_padded_h = V3D_ALIGN(level_h, mb_height);
    }
    else
    {
        v3d_u32 ub_pad;

        *out_padded_w = V3D_ALIGN(level_w, 4 * mb_width);
        *out_padded_h = V3D_ALIGN(level_h, mb_height);

        ub_pad = v3d_get_ub_pad(mb_height, *out_padded_h);
        *out_padded_h += ub_pad * mb_height;
        *out_ub_pad = ub_pad;

        /* MESA's XOR-selection rule (v3dv_image.c) -- only true when the
         * padded height lands exactly on a page-cache-block boundary.
         * NOTHING to do with width. */
        if ((*out_padded_h / mb_height) % V3D_PAGE_CACHE_UB_ROWS == 0)
            *out_format = V3D_MEMORY_FORMAT_UIF_XOR;
        else
            *out_format = V3D_MEMORY_FORMAT_UIF_NO_XOR;
    }
}

/* v3d_texture_alloc for `faces` faces: 1, a 2D texture; 6, a cube map, each
 * face's level 0 at f * cube_stride (V3DTexture.cube). `depth` slices for a
 * 3D texture (0: none); block_bytes 8 or 16 for 4x4 blocks in data_format
 * (V3DTexture.block_bytes), 0 for RGBA8 texels. */
static int v3d_texture_alloc_faces(V3DDevice* device, V3DTexture* tex, v3d_u16 width, v3d_u16 height,
                                   int faces, v3d_u16 depth, v3d_u8 block_bytes, v3d_u8 data_format)
{
    v3d_u32 numComponents = block_bytes ? block_bytes : 4;
    v3d_u32 bw = block_bytes ? 4 : 1;
    v3d_u32 utile_w, utile_h, mb_width, mb_height;
    v3d_u32 padded_width, padded_height;
    v3d_u32 bytes, stride = 0;
    enum v3d_memory_format format;

    memset(tex, 0, sizeof(*tex));

    /* UIF allocation size: v3d_get_uif_pixel_offset (v3d_hw.c)'s macroblock
     * addressing -- identical to MESA's own v3d_get_uif_pixel_offset
     * (broadcom/common/v3d_tiling.c) -- computes tile addresses assuming
     * the image is at least 4 macroblock-columns wide. For narrower images
     * the computed mb_id legitimately exceeds what a naive width*height*4
     * allocation provides room for: laid out as UIF, a 16x16 RGBA8 texture
     * (only 2 macroblock-columns wide) reaches mb_id 5 for its last
     * macroblock, but only 4 macroblocks (mb_id 0-3) fit in 16*16*4=1024
     * bytes. The addressing math itself is correct (V3D requires it); the
     * allocation must be sized for it. As in MESA's texture-sizing code
     * (v3dv_image.c), UIF-tiled allocations pad WIDTH up to a multiple of
     * 4 macroblock-columns (not just the raw pixel width), and height up
     * to one macroblock. An allocation that is too small is written past
     * its end, corrupting whatever heap memory sits right after it; the
     * damage can surface much later as a crash in unrelated code, such as
     * the context teardown.
     *
     * This applies to images that use full UIF (>2 UIF blocks wide and taller
     * than one utile); the others use LINEARTILE or UBLINEAR with their own
     * padding (see the tiling-format comment above). */
    utile_w = v3d_utile_width((int)numComponents);
    utile_h = v3d_utile_height((int)numComponents);
    mb_width = utile_w * 2;
    mb_height = utile_h * 2;

    {
        /* The decision lives in v3d_texture_level_layout so the mip chain
         * runs the identical code rather than a second copy of it. */
        v3d_u32 ub_pad = 0;
        v3d_texture_level_layout(((v3d_u32)width + bw - 1) / bw, ((v3d_u32)height + bw - 1) / bw,
                                 utile_w, utile_h, &format, &padded_width, &padded_height, &ub_pad);
        tex->ub_pad = (v3d_u8)ub_pad;
    }

    tex->tiling_format = (v3d_u8)format;

    /* A cube map: six faces, each starting 64-byte aligned after the one
     * before (MESA's cube_map_stride: level 0's end, aligned to 64). */
    bytes = padded_width * padded_height * numComponents * (depth ? (v3d_u32)depth : 1);
    if (faces > 1)
    {
        stride = V3D_ALIGN(bytes, 64);
        bytes = stride * (v3d_u32)faces;
    }
    if (v3d_mem_alloc(device, &tex->texture_mem, bytes + 256) < 0)
        return -1;

    tex->width = width;
    tex->height = height;
    tex->format = V3D_SRCFMT_RGBA8;
    tex->min_filter = V3D_TEXFILTER_NEAREST;
    tex->mag_filter = V3D_TEXFILTER_NEAREST;
    tex->mip_filter_nearest = 1;
    tex->wrap_s = V3D_TEXWRAP_BORDER;
    tex->wrap_t = V3D_TEXWRAP_BORDER;
    tex->resident = 0;
    tex->dirty = 1;
    /* GL_SGIS_texture_lod's defaults: no level range, no LOD clamp (GL's
     * 1000/-1000/1000). texture.c carries a texture's own across this. */
    tex->max_level_gl = 255;
    tex->min_lod = -128;
    tex->max_lod = 127;
    tex->lod_key = V3D_TEX_LOD_KEY(tex);

    /* Level 0 recorded as slice 0 so the chain and non-chain paths read the
     * same way downstream. num_levels 1 means "no chain" -- the state this
     * texture keeps unless a level > 0 upload promotes it. */
    tex->num_levels = 1;
    tex->levels[0].offset = 0;
    tex->levels[0].stride = padded_width * numComponents;
    tex->levels[0].padded_w = (v3d_u16)padded_width;
    tex->levels[0].padded_h = (v3d_u16)padded_height;
    tex->levels[0].tiling_format = (v3d_u8)format;
    tex->levels[0].ub_pad = tex->ub_pad;

    if (faces > 1)
    {
        tex->cube = 1;
        tex->cube_stride = stride;
    }
    tex->block_bytes = block_bytes;
    tex->data_format = data_format;
    tex->depth = depth;
    tex->dim3 = depth ? 1 : 0;
    return 0;
}

int v3d_texture_alloc(V3DDevice* device, V3DTexture* tex, v3d_u16 width, v3d_u16 height)
{
    return v3d_texture_alloc_faces(device, tex, width, height, 1, 0, 0, 0);
}

int v3d_texture_alloc_cube(V3DDevice* device, V3DTexture* tex, v3d_u16 size)
{
    return v3d_texture_alloc_faces(device, tex, size, size, 6, 0, 0, 0);
}

int v3d_texture_alloc_compressed(V3DDevice* device, V3DTexture* tex, v3d_u16 width, v3d_u16 height,
                                 v3d_u8 block_bytes, v3d_u8 data_format)
{
    return v3d_texture_alloc_faces(device, tex, width, height, 1, 0, block_bytes, data_format);
}

int v3d_texture_alloc_3d(V3DDevice* device, V3DTexture* tex, v3d_u16 width, v3d_u16 height, v3d_u16 depth)
{
    return v3d_texture_alloc_faces(device, tex, width, height, 1, depth ? depth : 1, 0, 0);
}

/* v3d_texture.h's backend-local BC names are the texture state's own types. */
typedef char v3d_texdata_bc1_pin[(V3D_TEXDATA_BC1 == V3D_TEXTURE_DATA_FORMAT_BC1) ? 1 : -1];
typedef char v3d_texdata_bc2_pin[(V3D_TEXDATA_BC2 == V3D_TEXTURE_DATA_FORMAT_BC2) ? 1 : -1];
typedef char v3d_texdata_bc3_pin[(V3D_TEXDATA_BC3 == V3D_TEXTURE_DATA_FORMAT_BC3) ? 1 : -1];

/* MESA's v3d_setup_slices: level 0 has the real depth, every level below it
 * the power-of-two padded one's (v3d_get_dimension_mpad(depth, 1, 1) * 2). */
v3d_u32 v3d_texture_level_depth(const V3DTexture* tex, v3d_u8 level)
{
    if (!tex->depth)
        return 1;
    if (level == 0)
        return tex->depth;
    return v3d_minify(v3d_next_pot(v3d_minify((v3d_u32)tex->depth, 1)) * 2, level);
}

/*
 * Builds the full mip-chain layout for a texture that already holds level 0,
 * reallocating and carrying level 0's existing bytes across.
 *
 * Layout is MESA's v3d_setup_slices, which is not the obvious one and is worth
 * stating plainly because both surprises are silent if you get them wrong:
 *
 *   1. Levels are packed SMALLEST FIRST. The loop runs downward from the last
 *      level accumulating an offset, so level 0 lands at the HIGHEST offset,
 *      and afterwards every level shifts up so level 0's OFFSET is 4K-aligned
 *      (relative to the 256-aligned base; the hardware wants that for UIF XOR).
 *   2. From level 2 down, dimensions come from the POWER-OF-TWO-PADDED base,
 *      not from minifying the real one. MESA's v3d_get_dimension_mpad exists
 *      solely for this. The two can disagree for a non-power-of-two size: at
 *      width 12, level 1 is 6, so the padded base is 16 and level 2 is 4 --
 *      not 12 >> 2 = 3.
 *
 * Promotion is a memcpy because level 0's layout does not depend on whether a
 * chain follows it -- same tiling, padded dimensions, stride and size, only
 * the offset moves.
 *
 * Returns 0 on success, -1 if the new allocation fails; the texture is then
 * left exactly as it was (tex->texture_mem and tex->levels[] restored), so the
 * caller can carry on unmipped.
 */
int v3d_texture_alloc_mipchain(V3DDevice* device, V3DTexture* tex, v3d_u8 want_levels)
{
    /* A compressed texture's levels count 4x4 blocks of block_bytes; a 3D
     * texture's hold v3d_texture_level_depth slices each (V3DTexture). */
    v3d_u32 numComponents = tex->block_bytes ? tex->block_bytes : 4;
    v3d_u32 bw = tex->block_bytes ? 4 : 1;
    v3d_u32 utile_w = v3d_utile_width((int)numComponents);
    v3d_u32 utile_h = v3d_utile_height((int)numComponents);
    v3d_u32 mb_height = utile_h * 2;
    v3d_u32 pot_w, pot_h, offset = 0, total, pad;
    v3d_mem old_mem;
    v3d_u32 level0_size;
    int i;
    /* A cube map moves its six faces, each a whole tree at cube_stride
     * (V3DTexture.cube); a 2D texture is the one face 0. */
    int faces = tex->cube ? 6 : 1;
    v3d_u32 old_stride = tex->cube_stride, new_stride = 0;
    v3d_u32 old_level0 = tex->levels[0].offset;
    /* The layout loop below rewrites levels[] before the allocation, so a
     * failed allocation must put the old table back. */
    v3d_u8 saved_levels[sizeof(tex->levels)];

    if (want_levels <= 1) return 0;
    if (want_levels > V3D_MAX_MIP_LEVELS) want_levels = V3D_MAX_MIP_LEVELS;
    if (tex->num_levels >= want_levels) return 0;  /* already big enough */

    /* pot_* per MESA's v3d_get_dimension_mpad(dim, 1, block): the next power
     * of two of the level-1 dimension in blocks, doubled back to level-0
     * scale, in texels. */
    pot_w = v3d_next_pot((v3d_minify((v3d_u32)tex->width, 1) + bw - 1) / bw) * bw * 2;
    pot_h = v3d_next_pot((v3d_minify((v3d_u32)tex->height, 1) + bw - 1) / bw) * bw * 2;

    memcpy(saved_levels, tex->levels, sizeof(tex->levels));
    for (i = (int)want_levels - 1; i >= 0; i--)
    {
        v3d_u32 lw = (i < 2) ? v3d_minify((v3d_u32)tex->width, (v3d_u32)i)
                             : v3d_minify(pot_w, (v3d_u32)i);
        v3d_u32 lh = (i < 2) ? v3d_minify((v3d_u32)tex->height, (v3d_u32)i)
                             : v3d_minify(pot_h, (v3d_u32)i);
        enum v3d_memory_format fmt;
        v3d_u32 pw, ph, ubp, sz;

        v3d_texture_level_layout((lw + bw - 1) / bw, (lh + bw - 1) / bw, utile_w, utile_h,
                                 &fmt, &pw, &ph, &ubp);

        sz = ph * pw * numComponents * v3d_texture_level_depth(tex, (v3d_u8)i);

        tex->levels[i].offset = offset;
        tex->levels[i].stride = pw * numComponents;
        tex->levels[i].padded_w = (v3d_u16)pw;
        tex->levels[i].padded_h = (v3d_u16)ph;
        tex->levels[i].tiling_format = (v3d_u8)fmt;
        tex->levels[i].ub_pad = (v3d_u8)ubp;

        /* The hardware aligns level 1's base to a page when level 1 or below
         * could be UIF XOR; lower levels inherit it by being power-of-two
         * sized. MESA does the same, at the same place. */
        if (i == 1 && pw > 4 * (utile_w * 2) &&
            ph > V3D_PAGE_CACHE_MINUS_1_5_UB_ROWS * mb_height)
            sz = V3D_ALIGN(sz, V3D_UIFCFG_PAGE_SIZE);

        offset += sz;
    }

    total = offset;
    pad = V3D_ALIGN(tex->levels[0].offset, V3D_UIFCFG_PAGE_SIZE) - tex->levels[0].offset;
    if (pad)
    {
        total += pad;
        for (i = 0; i < (int)want_levels; i++)
            tex->levels[i].offset += pad;
    }

    level0_size = (v3d_u32)tex->levels[0].padded_h * tex->levels[0].stride * v3d_texture_level_depth(tex, 0);

    /* A cube map: six trees, each from a 64-byte aligned start after the one
     * before (MESA: cube_map_stride = align(level 0's offset + size, 64)). */
    if (faces > 1)
    {
        new_stride = V3D_ALIGN(tex->levels[0].offset + level0_size, 64);
        total = new_stride * (v3d_u32)faces;
    }

    /* Allocate the new home BEFORE touching the old one, so a failure leaves
     * the old allocation in place. */
    old_mem = tex->texture_mem;
    if (v3d_mem_alloc(device, &tex->texture_mem, total + 256) < 0)
    {
        tex->texture_mem = old_mem;
        memcpy(tex->levels, saved_levels, sizeof(tex->levels));
        E(("v3d_texture_alloc_mipchain: alloc FAILED (size=%lu) -- staying unmipped\n",
           (ULONG)(total + 256)));
        return -1;
    }

    /* Carry level 0 across. Its tiled bytes are valid as-is: only the offset
     * changed, not the layout. Every face's, for a cube map. */
    for (i = 0; i < faces; i++)
        memcpy((char*)V3D_ALIGN_UP((v3d_uintptr)tex->texture_mem.hostptr, 256)
                   + (v3d_u32)i * new_stride + tex->levels[0].offset,
               (const char*)V3D_ALIGN_UP((v3d_uintptr)old_mem.hostptr, 256)
                   + (v3d_u32)i * old_stride + old_level0,
               level0_size);
    if (faces > 1)
        tex->cube_stride = new_stride;

    /* PARKED, not freed: level 0's base address moves here, and a draw binned
     * earlier this frame may still name the old one. Park failure is not fatal
     * on this path -- the promotion has already succeeded and the texture is
     * correct -- but the old block is then freed immediately, which keeps the
     * hazard parking exists to avoid: such a draw may still name it. */
    if (v3d_texture_retire_mem(device, &old_mem) < 0)
        v3d_mem_free(device, &old_mem);

    tex->num_levels = want_levels;
    tex->mipmap_count = (v3d_u8)(want_levels - 1);
    tex->dirty = 1;

    /* Keep the scalar layout fields describing level 0. The loop above
     * recomputed levels[0] from (tex->width, tex->height) -- the same inputs
     * v3d_texture_alloc used -- so these already agree, but the shader state's
     * level_0_is_strictly_uif/level_0_xor_enable/level_0_ubpad bits read the
     * scalars while the uploads read levels[]. Writing them back makes that
     * agreement enforced rather than merely true. */
    tex->tiling_format = (enum v3d_memory_format)tex->levels[0].tiling_format;
    tex->ub_pad        = tex->levels[0].ub_pad;

    return 0;
}

void v3d_texture_free(V3DDevice* device, V3DTexture* tex)
{
    v3d_mem_free(device, &tex->texture_mem);
    tex->resident = 0;
    tex->dirty = 0;
}

/* ====================================================================
 * TEXTURE RENAMING -- the mid-frame reuse hazard.
 *
 * This is a tile renderer: a draw is BINNED carrying the texture's ADDRESS and
 * no texel is read until the pass renders. v3d_texture_emit_state bakes that
 * address into a shader-state record (the `texture_base_pointer_rshift_6` field
 * below), and the command list carries only that snapshot -- never a
 * V3DTexture*. So modifying a texture's bytes after a draw has been binned
 * against it retroactively changes what that earlier draw samples: upload A,
 * draw left, upload B, draw right renders B on both sides.
 *
 * Giving the new contents a FRESH allocation, and letting the already-binned
 * draws keep the old one, fixes that without the GPU ever stalling. It is the
 * standard buffer-renaming answer and it exploits the same property: because
 * the address is a snapshot, the old block stays correct for as long as we
 * decline to free it.
 *
 * WHY NOT SPLIT THE PASS: splitting is also correct, and ruinous for an
 * application that uploads into ONE shared scratch texture and draws
 * immediately, once per surface -- a frame with N such surfaces pays N-1
 * full-screen store/reload cycles with two blocking GPU waits each, against
 * zero stalls for a rename.
 *
 * THE OLD BLOCK CANNOT BE FREED IMMEDIATELY. The command list naming it is
 * submitted at present time and the GPU finishes with it asynchronously, so a
 * FreeVec here would hand the system pool memory the hardware is still reading.
 * Parked blocks are therefore released only once a render wait has actually
 * succeeded -- see v3d_texture_drain_parked and its caller in gl/src/context.c.
 * ==================================================================== */

/* Capped deliberately, and OVERFLOW IS NOT SILENT: v3d_texture_park_mem returns
 * failure, and v3d_texture_rename then fails so its caller falls back to the
 * synchronous pass split, which is slow but correct. */
/* SIZED FOR SPEED, NOT FOR MEMORY. The target has RAM to spare and does not
 * have bandwidth to spare, so both caps are set well past any realistic
 * per-frame rename count; they exist to never be reached.
 *
 * Peak memory is roughly (renames per frame) x 2 x texture size, not
 * V3D_TEX_PARK_MAX x 2: blocks MOVE from the park list into the pool at the
 * drain, they do not accumulate in both. For a 128x128 texture (65,856 bytes)
 * even 200 renames a frame is about 26MB.
 *
 * THE POOL MUST NOT BE SMALLER THAN THE PARK LIST. A smaller pool throws every
 * drained block past its capacity at FreeVec and makes the next frame
 * re-AllocVec it -- with MEMF_REVERSE (a last-fit scan) and MEMF_CLEAR zeroing
 * a block about to be overwritten. Keep them equal.
 *
 * 4096, A BOUND THAT CAN BE STATED. The list only accumulates between presents
 * -- gl_FramePresent marks every parked block submitted and the next successful
 * wait drains them -- so what matters is the most that can be parked in ONE
 * frame. For DELETES that is bounded: a texture is deleted once, so at most
 * textureObjectCount-1 of them, 4095 at the default name table. A whole level
 * teardown in a single frame fits exactly, which is the reachable case.
 *
 * RENAMES are not bounded that way (one texture can be renamed repeatedly), so
 * the list can still fill -- but a rename that cannot park fails SAFE: the
 * caller falls back to a synchronous pass split, slow and correct.
 * glDeleteTextures leaks a block it cannot park rather than freeing it.
 *
 * MEMORY COST: s_park 69,632 bytes and s_pool 65,536, so 135,168 together --
 * essentially all of this object's BSS, and the library's BSS total is 184,548
 * bytes. That makes them the largest BSS consumer in the driver by a wide
 * margin; the assembler's buffers no longer count, being allocated only while
 * a context's shaders assemble.
 *
 * AND NO FRAME TIME COST. Heretic II and Quake 2 are the heaviest rename
 * workloads there are -- the live renderers with the most per-frame
 * uploads -- so the deeper tail of tex_pool_alloc's linear scan is simply
 * never reached. The scan is O(pool depth) per rename and the pool fills to
 * roughly the renames in a frame, so it is quadratic in that count; no live
 * game gets near the deep end. g_mglv3d_texture_rename_fails leaving 0 is
 * what keeps that true: if it ever moves, bucket this pool by size the way
 * MESA's v3d_bo_cache does (size_list[] indexed by size/4096) instead of
 * tuning the cap. */
#define V3D_TEX_PARK_MAX 4096
#define V3D_TEX_POOL_MAX V3D_TEX_PARK_MAX

typedef struct {
    v3d_mem mem;
    v3d_u8  submitted;   /* 1 once a CL that may name this block has been submitted */
    v3d_u8  release;     /* 1: freed at the drain, never pooled (v3d_texture_retire_mem) */
    V3DDevice* owner;    /* the context (its device) whose command lists may name it */
} v3d_parked_mem;

static v3d_parked_mem s_park[V3D_TEX_PARK_MAX];
static int s_park_count = 0;
/* Blocks parked and released, and drains run, since the library opened: what
 * glDeleteTextures' overflow report (v3d_texture_park_census) reads. */
static ULONG s_parked_total, s_drained_total, s_drain_calls;

/* Recycling pool, fed ONLY from the drain (never from the park -- a block still
 * in flight must not be handed back out). Keyed on exact requested size, which
 * is sufficient because tiling is a pure address permutation of
 * (width, height, cpp): two allocations of the same requested size and the same
 * dimensions have identical layout. It exists to dodge AllocVec's MEMF_CLEAR,
 * which would otherwise zero the whole block on every rename for nothing --
 * every caller either copies the old texels over the whole block or is about
 * to overwrite it. */
static v3d_mem s_pool[V3D_TEX_POOL_MAX];
static int s_pool_count = 0;

/* Renames performed, monotonic. This is the direct measurement of how often the
 * hazard actually fires. Costs one increment on a path that is already
 * allocating. */
int g_mglv3d_texture_renames = 0;

/* Times a rename could NOT be done -- out of memory, or the park list full --
 * and the caller had to fall back to a synchronous pass split. Should be 0 on
 * a healthy machine; a non-zero value is the signal to raise V3D_TEX_PARK_MAX
 * rather than to go looking for a rendering bug. */
int g_mglv3d_texture_rename_fails = 0;

/* Times glDeleteTextures could not park a block even after flushing the render
 * in flight, and therefore LEAKED it rather than freeing memory a draw already
 * binned this frame will name. Should be 0 on any real workload: reaching it
 * needs more than V3D_TEX_PARK_MAX parks between two presents. */
int g_mglv3d_texture_park_overflows = 0;

static int tex_pool_alloc(V3DDevice* device, v3d_mem* out, v3d_u32 size)
{
    int i;

    for (i = 0; i < s_pool_count; i++)
    {
        if (s_pool[i].size == size)
        {
            *out = s_pool[i];
            s_pool[i] = s_pool[--s_pool_count];
            return 0;
        }
    }
    return v3d_mem_alloc(device, out, size);
}

/* The pool for other GPU blocks that
 * are parked and recreated at the same size -- buffer objects' GPU copies
 * (gl/src/buffer.c). Without it every parked copy would land in the pool and
 * stay there, matched by no texture's size. */
int v3d_mem_pool_alloc(V3DDevice* device, v3d_mem* out, v3d_u32 size)
{
    return tex_pool_alloc(device, out, size);
}

static int tex_park(V3DDevice* device, v3d_mem* mem, v3d_u8 release)
{
    if (!mem->hostptr)
        return 0;                    /* nothing to park */
    if (s_park_count >= V3D_TEX_PARK_MAX)
        return -1;                   /* caller must fall back -- never drop silently */

    s_park[s_park_count].mem = *mem;
    s_park[s_park_count].submitted = 0;
    s_park[s_park_count].release = release;
    s_park[s_park_count].owner = device;
    s_park_count++;
    s_parked_total++;

    /* The caller no longer owns the block; zeroing here makes a stray
     * v3d_mem_free on it a no-op rather than a double free. */
    mem->size = 0;
    mem->handle = 0;
    mem->busaddr = 0;
    mem->hostptr = 0;
    return 0;
}

int v3d_texture_park_mem(V3DDevice* device, v3d_mem* mem)
{
    return tex_park(device, mem, 0);
}

/* THE POOL IS FOR SAME-SIZE RECREATIONS ONLY. tex_pool_alloc is called by
 * v3d_texture_rename and v3d_mem_pool_alloc (buffer objects' and display-list
 * blocks' GPU copies) -- v3d_texture_alloc and the mip-chain promotion
 * allocate fresh -- so a deleted texture's block that went into the pool stayed there,
 * allocated, until the context was deleted: each deleted 2048x2048 texture
 * kept its 16.8 MB, and a game that deletes its textures at every level change
 * gained the whole set each time. Such a block is parked only for the GPU's
 * sake and freed at the drain. */
int v3d_texture_retire_mem(V3DDevice* device, v3d_mem* mem)
{
    return tex_park(device, mem, 1);
}

/* SEVERAL CONTEXTS: only the presenting context's own blocks become
 * submitted, and only its own render wait drains them (below) -- one
 * context's wait says nothing about another's command lists. */
void v3d_texture_parked_mark_submitted(V3DDevice* device)
{
    int i;

    for (i = 0; i < s_park_count; i++)
        if (s_park[i].owner == device)
            s_park[i].submitted = 1;
}

void v3d_texture_drain_parked(V3DDevice* device)
{
    int i = 0;

    s_drain_calls++;
    while (i < s_park_count)
    {
        /* Parked but NOT yet submitted: the CL naming it has not gone to the
         * hardware, so this block is still live for a draw in the frame being
         * built right now. MGLFlushPendingRender can run in that state. */
        if (!s_park[i].submitted || s_park[i].owner != device)
        {
            i++;
            continue;
        }

        if (!s_park[i].release && s_pool_count < V3D_TEX_POOL_MAX)
            s_pool[s_pool_count++] = s_park[i].mem;
        else
            v3d_mem_free(device, &s_park[i].mem);

        /* Swap-remove; do NOT advance i -- the element just moved into this
         * slot has not been tested yet. */
        s_park[i] = s_park[--s_park_count];
        s_drained_total++;
    }
}

/* What the park list holds, for glDeleteTextures' report when it overflows:
 * c[0] all blocks, c[1] this device's, c[2] of those submitted, c[3] of those
 * deletes (released at the drain, never pooled), c[4] blocks parked, c[5]
 * released and c[6] drains run since the library opened. Blocks of a device
 * no longer alive are among c[0] - c[1]: nothing drains them. */
void v3d_texture_park_census(V3DDevice* device, ULONG* c)
{
    int i;

    c[0] = (ULONG)s_park_count;
    c[1] = c[2] = c[3] = 0;
    for (i = 0; i < s_park_count; i++)
    {
        if (s_park[i].owner != device)
            continue;
        c[1]++;
        if (s_park[i].submitted)
            c[2]++;
        if (s_park[i].release)
            c[3]++;
    }
    c[4] = s_parked_total;
    c[5] = s_drained_total;
    c[6] = s_drain_calls;
}

void v3d_texture_drain_parked_all(V3DDevice* device)
{
    int i;

    /* The dying context's parked blocks; another context's stay parked. */
    i = 0;
    while (i < s_park_count)
    {
        if (s_park[i].owner == device)
        {
            v3d_mem_free(device, &s_park[i].mem);
            s_park[i] = s_park[--s_park_count];
            s_drained_total++;
            continue;
        }
        i++;
    }

    for (i = 0; i < s_pool_count; i++)
        v3d_mem_free(device, &s_pool[i]);
    s_pool_count = 0;
}

int v3d_texture_rename(V3DDevice* device, V3DTexture* tex, int copy_old)
{
    v3d_mem old_mem;
    v3d_u32 size;

    if (!tex || !tex->texture_mem.hostptr)
        return -1;

    size    = tex->texture_mem.size;
    old_mem = tex->texture_mem;

    /* Allocate BEFORE parking, so a failure leaves the texture exactly as it
     * was and the caller can fall back to the pass split. Same ordering
     * discipline v3d_texture_alloc_mipchain already uses. */
    if (tex_pool_alloc(device, &tex->texture_mem, size) < 0)
    {
        tex->texture_mem = old_mem;
        g_mglv3d_texture_rename_fails++;
        return -1;
    }

    if (copy_old)
    {
        /* Between the 256-ALIGNED BASES, never the raw hostptrs. Each AllocVec
         * block is only 64-aligned and carries its own slack up to the 256
         * boundary, so a hostptr-to-hostptr copy would shear the whole image by
         * the difference between the two slacks -- which is zero often enough
         * to look like it works. This is the same arithmetic
         * v3d_texture_alloc_mipchain uses to carry level 0 across, and it is
         * exact for the same reason: tiling is a pure address permutation fixed
         * by (width, height, cpp), so two allocations of the same dimensions
         * are byte-identical in layout.
         *
         * size - 256 is the guaranteed-usable span from the aligned base: the
         * raw block is size + V3D_ALLOCVEC_ALIGN and the base sits at most 192
         * bytes past hostptr. */
        memcpy((char*)V3D_ALIGN_UP((v3d_uintptr)tex->texture_mem.hostptr, 256),
               (const char*)V3D_ALIGN_UP((v3d_uintptr)old_mem.hostptr, 256),
               (size_t)(size - 256));
    }

    if (v3d_texture_park_mem(device, &old_mem) < 0)
    {
        /* Park list full. Undo cleanly rather than free a block the GPU may
         * still be reading -- the caller falls back to a pass split. */
        v3d_mem_free(device, &tex->texture_mem);
        tex->texture_mem = old_mem;
        g_mglv3d_texture_rename_fails++;
        return -1;
    }

    g_mglv3d_texture_renames++;

    /* The new block cannot be named by any already-binned draw, so a SECOND
     * modification before the next draw is free -- it takes the in-place path.
     * This is what keeps repeated uploads to one texture from renaming more
     * than once per intervening draw. */
    tex->last_draw_frame = 0;
    tex->dirty = 1;
    return 0;
}

/* The image height a level's tiled layout is computed with. For the UIF
 * tilings that is the level's padded height, ub_pad included: the TMU reads a
 * UIF level in columns of that many UIF blocks, also for UIF_NO_XOR, where
 * v3d_texture_emit_state hands it no ub_pad (measured: a 480x270 RGBA8
 * texture, 34 blocks high plus a ub_pad of 4, is sampled in columns of 38).
 * MESA's uploads pass slice->padded_height the same way. The other tilings
 * keep the level's own height. */
static v3d_u32 v3d_texture_tiling_h(const V3DTexture* tex, v3d_u8 level, v3d_u32 level_h)
{
    if (tex->levels[level].tiling_format == V3D_MEMORY_FORMAT_UIF_XOR ||
        tex->levels[level].tiling_format == V3D_MEMORY_FORMAT_UIF_NO_XOR)
        return (v3d_u32)tex->levels[level].padded_h;
    return level_h;
}

/*
 * Uploads one mip level. Higher levels differ from level 0 only in where they
 * land and which tiling they use, both of which v3d_texture_alloc_mipchain
 * already decided.
 *
 * Note the dimensions here are the level's REAL ones (width >> level), not
 * the padded ones in tex->levels[]: the padding is how much memory the level
 * occupies, the real size is how much data the application actually hands
 * over, and mixing them up would tile the wrong number of rows. The column
 * height the tiler addresses with is the layout's, though
 * (v3d_texture_tiling_h): the box is the data, the height is where it goes.
 */
static void v3d_texture_upload_at(V3DDevice* device, V3DTexture* tex, v3d_u8 face, v3d_u8 level,
                                  const void* src, v3d_u32 srcStride);

void v3d_texture_upload_rgba8_level(V3DDevice* device, V3DTexture* tex, v3d_u8 level,
                                     const void* src, v3d_u32 srcStride)
{
    v3d_texture_upload_at(device, tex, 0, level, src, srcStride);
}

/* A cube map's face only: nothing is written into a texture that is not one
 * (texture.c refuses the target, GL_INVALID_OPERATION, before it gets here). */
void v3d_texture_upload_rgba8_face(V3DDevice* device, V3DTexture* tex, v3d_u8 face, v3d_u8 level,
                                   const void* src, v3d_u32 srcStride)
{
    if (!tex->cube || face >= 6)
        return;
    v3d_texture_upload_at(device, tex, face, level, src, srcStride);
}

/* The one upload implementation: a 2D texture is face 0. A cube map's face f
 * is a whole mip tree at f * cube_stride (V3DTexture.cube). */
static void v3d_texture_upload_at(V3DDevice* device, V3DTexture* tex, v3d_u8 face, v3d_u8 level,
                                  const void* src, v3d_u32 srcStride)
{
    struct ExecBase* const SysBase = device->sysbase;
    char* tiledData;
    v3d_u32 level_w, level_h, dstStride;
    v3d_texture_box box;
    enum v3d_memory_format format;
    ULONG len;

    if (level >= tex->num_levels) return;

    level_w = v3d_minify((v3d_u32)tex->width, (v3d_u32)level);
    level_h = v3d_minify((v3d_u32)tex->height, (v3d_u32)level);
    dstStride = level_w * 4;

    tiledData = (char*)V3D_ALIGN_UP((v3d_uintptr)tex->texture_mem.hostptr, 256)
                + (v3d_u32)face * tex->cube_stride + tex->levels[level].offset;

    /* Use whatever format the allocation actually decided (LINEARTILE/
     * UBLINEAR_1/UBLINEAR_2/full UIF), never an assumed full UIF -- must
     * match exactly, since the padding was computed for THIS format
     * specifically. Per level: a 256x256 UIF_XOR base legitimately has
     * LINEARTILE tail levels. */
    format = (enum v3d_memory_format)tex->levels[level].tiling_format;

    box.x = 0; box.y = 0; box.z = 0;
    box.width = (int)level_w;
    box.height = (int)level_h;
    box.depth = 1;

    /* No source (glTexImage2D with NULL pixels): the level is defined and its
     * texels left as allocated. The flush below still runs, so no dirty line
     * of the allocation is evicted over what a framebuffer job renders. */
    if (src)
        v3d_store_tiled_image(tiledData, dstStride, (void*)src, srcStride, format, 4,
                              (int)v3d_texture_tiling_h(tex, level, level_h), &box);

    /* One flush per upload -- AllocVec is v3d_mem_alloc's default backend
     * (v3d_device.c's V3D_MEM_USE_MAILBOX comment); harmless no-op on
     * the mailbox path. */
    len = (ULONG)tex->texture_mem.size;
    CachePreDMA(tex->texture_mem.hostptr, &len, 0);

    if (level > tex->max_level_uploaded)
        tex->max_level_uploaded = level;

    tex->resident = 1;
    tex->dirty = 0;
}

/* A level-0 call, so there is one upload implementation rather than two. */
void v3d_texture_upload_rgba8(V3DDevice* device, V3DTexture* tex, const void* src, v3d_u32 srcStride)
{
    v3d_texture_upload_rgba8_level(device, tex, 0, src, srcStride);
}

static void v3d_texture_upload_box_at(V3DDevice* device, V3DTexture* tex, v3d_u8 face, v3d_u8 level,
                                      const void* src, v3d_u32 srcStride,
                                      int xoffset, int yoffset, int width, int height);

void v3d_texture_upload_rgba8_subimage(V3DDevice* device, V3DTexture* tex, v3d_u8 level,
                                        const void* src, v3d_u32 srcStride,
                                        int xoffset, int yoffset, int width, int height)
{
    v3d_texture_upload_box_at(device, tex, 0, level, src, srcStride, xoffset, yoffset, width, height);
}

/* A cube map's face only, as v3d_texture_upload_rgba8_face. */
void v3d_texture_upload_rgba8_face_subimage(V3DDevice* device, V3DTexture* tex, v3d_u8 face, v3d_u8 level,
                                            const void* src, v3d_u32 srcStride,
                                            int xoffset, int yoffset, int width, int height)
{
    if (!tex->cube || face >= 6)
        return;
    v3d_texture_upload_box_at(device, tex, face, level, src, srcStride, xoffset, yoffset, width, height);
}

static void v3d_texture_upload_box_at(V3DDevice* device, V3DTexture* tex, v3d_u8 face, v3d_u8 level,
                                      const void* src, v3d_u32 srcStride,
                                      int xoffset, int yoffset, int width, int height)
{
    struct ExecBase* const SysBase = device->sysbase;
    char* tiledData;
    v3d_u32 level_w, level_h, dstStride;
    v3d_texture_box box;
    enum v3d_memory_format format;
    ULONG len;

    if (level >= tex->num_levels) return;

    level_w = v3d_minify((v3d_u32)tex->width,  (v3d_u32)level);
    level_h = v3d_minify((v3d_u32)tex->height, (v3d_u32)level);
    dstStride = level_w * 4;

    tiledData = (char*)V3D_ALIGN_UP((v3d_uintptr)tex->texture_mem.hostptr, 256)
                + (v3d_u32)face * tex->cube_stride + tex->levels[level].offset;

    /* Same rule as v3d_texture_upload_rgba8_level -- a sub-image update
     * targets the SAME already-resident texture, so it must use the same
     * tiling format that level was actually allocated with. Per level: a
     * 256x256 UIF_XOR base legitimately has LINEARTILE tail levels, and
     * the padding was computed for THAT format. */
    format = (enum v3d_memory_format)tex->levels[level].tiling_format;

    box.x = xoffset;
    box.y = yoffset;
    box.z = 0;
    box.width = width;
    box.height = height;
    box.depth = 1;

    v3d_store_tiled_image(tiledData, dstStride, (void*)src, srcStride, format, 4,
                          (int)v3d_texture_tiling_h(tex, level, level_h), &box);

    /* Flush the whole texture_mem region, not just the sub-box -- matches
     * v3d_texture_upload_rgba8's own one-shot flush; the sub-box write
     * doesn't touch contiguous memory (tiled, not linear), so a precise
     * partial flush isn't straightforward and the whole-buffer flush is
     * cheap enough not to bother. */
    len = (ULONG)tex->texture_mem.size;
    CachePreDMA(tex->texture_mem.hostptr, &len, 0);
}

/* Compressed and 3D textures (V3DTexture.block_bytes, depth): one box of one
 * slice, in elements, at MESA's v3d_layer_offset -- the level's offset plus
 * z slices of padded_h * stride. As the uploads above otherwise. */
void v3d_texture_upload_box(V3DDevice* device, V3DTexture* tex, v3d_u8 level, v3d_u32 z,
                            const void* src, v3d_u32 srcStride,
                            int x, int y, int width, int height, int defines)
{
    struct ExecBase* const SysBase = device->sysbase;
    v3d_u32 cpp = tex->block_bytes ? tex->block_bytes : 4;
    v3d_u32 bw = tex->block_bytes ? 4 : 1;
    v3d_u32 level_w, level_h;
    char* tiledData;
    v3d_texture_box box;
    ULONG len;

    if (level >= tex->num_levels || z >= v3d_texture_level_depth(tex, level)) return;

    level_w = (v3d_minify((v3d_u32)tex->width, (v3d_u32)level) + bw - 1) / bw;
    level_h = (v3d_minify((v3d_u32)tex->height, (v3d_u32)level) + bw - 1) / bw;
    tiledData = (char*)V3D_ALIGN_UP((v3d_uintptr)tex->texture_mem.hostptr, 256) + tex->levels[level].offset
                + z * (v3d_u32)tex->levels[level].padded_h * tex->levels[level].stride;

    box.x = x; box.y = y; box.z = 0;
    box.width = width; box.height = height; box.depth = 1;
    if (src)
        v3d_store_tiled_image(tiledData, level_w * cpp, (void*)src, srcStride,
                              (enum v3d_memory_format)tex->levels[level].tiling_format, (int)cpp,
                              (int)v3d_texture_tiling_h(tex, level, level_h), &box);

    len = (ULONG)tex->texture_mem.size;
    CachePreDMA(tex->texture_mem.hostptr, &len, 0);

    if (defines)
    {
        if (level > tex->max_level_uploaded)
            tex->max_level_uploaded = level;
        tex->resident = 1;
        tex->dirty = 0;
    }
}

/* In UIF blocks, which are two utiles high: 8 rows of RGBA8, 4 of blocks. */
v3d_u32 v3d_texture_level0_ub(const V3DTexture* tex)
{
    if (tex->levels[0].tiling_format == V3D_MEMORY_FORMAT_UIF_XOR ||
        tex->levels[0].tiling_format == V3D_MEMORY_FORMAT_UIF_NO_XOR)
        return (v3d_u32)tex->levels[0].padded_h /
               (2 * v3d_utile_height(tex->block_bytes ? (int)tex->block_bytes : 4));
    return 0;
}

/* As the uploads tile it (image width times 4 for the tiled side), with the
 * TMU's column height, so a level the GPU stored reads back as it samples. */
void v3d_texture_load_rgba8_level0(const V3DTexture* tex, int x, int y, int width, int height,
                                   void* dst, v3d_u32 dstStride)
{
    char* tiled = (char*)V3D_ALIGN_UP((v3d_uintptr)tex->texture_mem.hostptr, 256) + tex->levels[0].offset;
    v3d_u32 ub = v3d_texture_level0_ub(tex);
    v3d_texture_box box;

    box.x = x; box.y = y; box.z = 0;
    box.width = width; box.height = height; box.depth = 1;
    v3d_load_tiled_image(dst, dstStride, tiled, (v3d_u32)tex->width * 4,
                         (enum v3d_memory_format)tex->levels[0].tiling_format, 4,
                         ub ? ub * 8 : (v3d_u32)tex->height, &box);
}

/*
 * BYTE ORDER. LE32 is a REAL 4-byte reversal, correct for actual 32-bit
 * integer fields (addresses, counts) that the 68k CPU and little-endian
 * V3D hardware must agree on as ONE number. Texel data is 4 INDEPENDENT
 * per-channel bytes, not one integer: the conventional word
 * (A<<24)|(R<<16)|(G<<8)|B would come out of LE32 as B,G,R,A in memory
 * (byte0=B), swapping R and B on screen. So every branch below builds its
 * word as (A<<24)|(B<<16)|(G<<8)|R -- R and B (or r8/b8) swapped relative
 * to the usual ARGB packing -- so that AFTER LE32's reversal, memory holds
 * genuine R,G,B,A (byte0=R). MESA's `v3dx_format_table.c` has hardware format
 * RGBA8 + identity swizzle expect byte0=R, matching
 * PIPE_FORMAT_R8G8B8A8_UNORM's own convention; BGRA-ordered memory needs
 * a non-identity SWIZ_ZYXW swizzle instead, which this driver's
 * `v3d_texture_emit_state` does NOT set -- it uses plain identity, so the
 * DATA must be genuine R,G,B,A in memory. This matches the direct-GL_RGBA
 * fast path (`GLTexImage2DNoMIP`'s srcfmt==V3D_SRCFMT_RGBA8 branch, which
 * skips this function entirely and copies the app's own R,G,B,A bytes
 * verbatim).
 */
void v3d_texture_convert_row(v3d_u32* dst, const v3d_u8* src, v3d_u32 count, v3d_u8 srcFormat)
{
    if (srcFormat == V3D_SRCFMT_RGBA8)
    {
        while (count--)
        {
            *dst++ = LE32(((v3d_u32)src[2] << 16) | ((v3d_u32)src[1] << 8) | ((v3d_u32)src[0] << 0) | ((v3d_u32)src[3] << 24));
            src += 4;
        }
    }
    else if (srcFormat == V3D_SRCFMT_ARGB8)
    {
        while (count--)
        {
            *dst++ = LE32(((v3d_u32)src[0] << 24) | ((v3d_u32)src[3] << 16) | ((v3d_u32)src[2] << 8) | ((v3d_u32)src[1] << 0));
            src += 4;
        }
    }
    else if (srcFormat == V3D_SRCFMT_BGRA8)
    {
        while (count--)
        {
            *dst++ = LE32(((v3d_u32)src[3] << 24) | ((v3d_u32)src[0] << 16) | ((v3d_u32)src[1] << 8) | ((v3d_u32)src[2] << 0));
            src += 4;
        }
    }
    else if (srcFormat == V3D_SRCFMT_ABGR8)
    {
        while (count--)
        {
            *dst++ = LE32(((v3d_u32)src[0] << 24) | ((v3d_u32)src[1] << 16) | ((v3d_u32)src[2] << 8) | ((v3d_u32)src[3] << 0));
            src += 4;
        }
    }
    else if (srcFormat == V3D_SRCFMT_BGR8)
    {
        while (count--)
        {
            *dst++ = LE32((0xffUL << 24) | ((v3d_u32)src[0] << 16) | ((v3d_u32)src[1] << 8) | ((v3d_u32)src[2] << 0));
            src += 3;
        }
    }
    else if (srcFormat == V3D_SRCFMT_RGB8)
    {
        while (count--)
        {
            *dst++ = LE32((0xffUL << 24) | ((v3d_u32)src[2] << 16) | ((v3d_u32)src[1] << 8) | ((v3d_u32)src[0] << 0));
            src += 3;
        }
    }
    else if (srcFormat == V3D_SRCFMT_ARGB4)
    {
        while (count--)
        {
            v3d_u16 val = *(const v3d_u16*)src;
            v3d_u32 a4 = (val >> 12) & 0xf, r4 = (val >> 8) & 0xf, g4 = (val >> 4) & 0xf, b4 = val & 0xf;
            v3d_u32 a8 = (a4 << 4) | a4, r8 = (r4 << 4) | r4, g8 = (g4 << 4) | g4, b8 = (b4 << 4) | b4;
            *dst++ = LE32((a8 << 24) | (b8 << 16) | (g8 << 8) | r8);
            src += 2;
        }
    }
    else if (srcFormat == V3D_SRCFMT_ARGB1555)
    {
        while (count--)
        {
            v3d_u16 val = *(const v3d_u16*)src;
            v3d_u32 a8 = (val & 0x8000) ? 255 : 0;
            v3d_u32 r5 = (val >> 10) & 0x1f, g5 = (val >> 5) & 0x1f, b5 = val & 0x1f;
            v3d_u32 r8 = (r5 << 3) | (r5 >> 2), g8 = (g5 << 3) | (g5 >> 2), b8 = (b5 << 3) | (b5 >> 2);
            *dst++ = LE32((a8 << 24) | (b8 << 16) | (g8 << 8) | r8);
            src += 2;
        }
    }
    else if (srcFormat == V3D_SRCFMT_RGB565)
    {
        while (count--)
        {
            v3d_u16 val = *(const v3d_u16*)src;
            v3d_u32 r5 = (val >> 11) & 0x1f, g6 = (val >> 5) & 0x3f, b5 = val & 0x1f;
            v3d_u32 r8 = (r5 << 3) | (r5 >> 2), g8 = (g6 << 2) | (g6 >> 4), b8 = (b5 << 3) | (b5 >> 2);
            *dst++ = LE32((0xffUL << 24) | (b8 << 16) | (g8 << 8) | r8);
            src += 2;
        }
    }
    else if (srcFormat == V3D_SRCFMT_LA8)
    {
        while (count--)
        {
            v3d_u8 l = src[0];
            v3d_u8 a = src[1];
            *dst++ = LE32(((v3d_u32)a << 24) | ((v3d_u32)l << 16) | ((v3d_u32)l << 8) | (v3d_u32)l);
            src += 2;
        }
    }
    /* Single-byte formats. GL_LUMINANCE reads as (L,L,L,1).
     * GL_ALPHA reads as (1,1,1,A): the fixed-function texture functions for
     * an ALPHA-format texture leave RGB untouched (MODULATE gives Cf, not
     * Cf*0), and the original MiniGL's own A8_ARGB conversion wrote RGB=0xF
     * for exactly that reason. (0,0,0,A) would multiply every modulated
     * colour to black. Same word layout as the LA8 branch above. */
    else if (srcFormat == V3D_SRCFMT_L8)
    {
        while (count--)
        {
            v3d_u8 l = *src++;
            *dst++ = LE32((0xffUL << 24) | ((v3d_u32)l << 16) | ((v3d_u32)l << 8) | (v3d_u32)l);
        }
    }
    else if (srcFormat == V3D_SRCFMT_A8)
    {
        while (count--)
        {
            v3d_u8 a = *src++;
            *dst++ = LE32(((v3d_u32)a << 24) | 0x00ffffffUL);
        }
    }
    else
    {
        D(("v3d_texture_convert_row: unsupported source format %d\n", (int)srcFormat));
    }
}

/*
 * An IEEE half for v / 255, v 0..255, rounded to nearest -- integers only,
 * so the caller's FPCR cannot move it. 255 is odd, so no quotient below
 * falls on a tie. 1/255 is 2^-8 and more, so no result is subnormal: k, the
 * shift that brings v / 255 into [1,2), is 1 to 8.
 */
static v3d_u32 v3d_unorm8_to_half(v3d_u32 v)
{
    v3d_u32 k, q;

    if (v == 0)
        return 0;
    if (v >= 255)
        return 0x3c00;
    for (k = 1; (v << k) < 255; k++)
        ;
    /* The significand with its leading one, 1024 to 2048 (2048 carries into
     * the exponent, which the addition below does by itself). */
    q = ((v << (k + 10)) + 127) / 255;
    return ((15 - k) << 10) + q - 1024;
}

/*
 * GL_ARB_texture_border_clamp: the border colour mode for tex's sampler, and
 * for V3D_BORDER_COLOR_FOLLOWS the four colour words.
 *
 * THE COLOUR IS THE TEXELS' OWN. The TMU puts the border in place of a
 * texel, before the texture state's swizzle (MESA's v3dx_state.c swaps a
 * BGRA or ALPHA format's border into the hardware channel order for that
 * reason), and every texture here is stored as RGBA8 with the base format's
 * missing components filled in (V3DTexture.no_alpha). So the border is
 * stored the same way, as GL takes it, "to match the texture's internal
 * format": RGB (r,g,b,1), LUMINANCE (r,r,r,1), LUMINANCE_ALPHA
 * (r,r,r,a), INTENSITY (r,r,r,r), ALPHA (1,1,1,a) -- white, as the ALPHA
 * texels are, so GL_MODULATE still passes the fragment colour through --
 * and RGBA (r,g,b,a). The RGB base reads alpha 1 through its swizzle
 * anyway; the 1 here makes the colour match a standard one where it can.
 *
 * Those standard colours, (0,0,0,0), (0,0,0,1) and (1,1,1,1), take a mode of
 * their own, as MESA chooses them. Any other one FOLLOWS in the record's
 * last four words, one IEEE half per word in its low 16 bits: the form V3D 4.2
 * takes with a 16-bit TMU return (MESA's F16 variants; draw.c's
 * output_type_32_bit is 0 for every texture).
 */
static v3d_u32 v3d_texture_border(const V3DTexture* tex, v3d_u32* word)
{
    v3d_u32 c[4];
    int i;

    c[0] = tex->border_r;
    c[1] = tex->border_g;
    c[2] = tex->border_b;
    c[3] = tex->border_a;
    switch (tex->no_alpha)
    {
        case V3D_TEXBASE_NOALPHA:         c[3] = 255; break;
        case V3D_TEXBASE_LUMINANCE:       c[1] = c[2] = c[0]; c[3] = 255; break;
        case V3D_TEXBASE_LUMINANCE_ALPHA: c[1] = c[2] = c[0]; break;
        case V3D_TEXBASE_INTENSITY:       c[1] = c[2] = c[3] = c[0]; break;
        case V3D_TEXBASE_ALPHA:           c[0] = c[1] = c[2] = 255; break;
        default:                          break;
    }

    if ((c[0] | c[1] | c[2]) == 0 && c[3] == 0)
        return V3D_BORDER_COLOR_0000;
    if ((c[0] | c[1] | c[2]) == 0 && c[3] == 255)
        return V3D_BORDER_COLOR_0001;
    if ((c[0] & c[1] & c[2] & c[3]) == 255)
        return V3D_BORDER_COLOR_1111;

    for (i = 0; i < 4; i++)
        word[i] = v3d_unorm8_to_half(c[i]);
    return V3D_BORDER_COLOR_FOLLOWS;
}

void v3d_texture_emit_state(V3DDevice* device, V3DContext* context, V3DTexture* tex,
                             ULONG* outTextureShaderStateAddress, ULONG* outTextureSamplerStateAddress)
{
    char* tiledData = (char*)V3D_ALIGN_UP((v3d_uintptr)tex->texture_mem.hostptr, 256);
    v3d_texture_shader_state* ts;
    v3d_sampler_state* ss;
    ULONG* swivel;
    UBYTE* swivel24;
    UWORD* swivel16;
    UBYTE temp;
    UBYTE minFilterNearest, magFilterNearest;
    v3d_u32 borderMode;
    v3d_u32 borderWord[4];

    /* Texture shader state (from the author's earlier rpiv3d.library). */
    /* Address is captured from the pointer the claim actually returns,
     * AFTER the claim -- not via CurrentBufferAddress() before it. If
     * THIS claim is what triggers state_buf to grow, the real data lands
     * in the NEW (post-growth) buffer; capturing the address beforehand
     * would bake in the OLD buffer's now-stale offset instead, feeding the
     * GPU an address that was never populated with this struct's real
     * values. */
    AlignBuffer(context, 16);
    ts = (v3d_texture_shader_state*)v3d_cl_claim_fast(device, &context->state_mem[context->build_slot], &context->state_buf[context->build_slot], sizeof(v3d_texture_shader_state), &context->frame);
    *outTextureShaderStateAddress = (ULONG)ts;

    /* Several of this struct's declared bitfields (reverse_standard_
     * border_color/ahdr/srgb/flip_s_and_t_on_incoming_request/
     * flip_texture_x_axis, array_stride_64_byte_aligned, pad2 and
     * friends, the trailing pad:32 word) are never explicitly assigned
     * below. Without this memset they would hold whatever was already
     * sitting in the destination memory, which is undefined on every
     * reuse of the state buffer, since v3d_cl_reset only rewinds the
     * write cursor and never re-zeros the buffer -- and whatever garbage
     * lands in texture_type/swizzle-adjacent/XOR-tiling bits can make the
     * TMU misinterpret the texture entirely. Zeroing the whole struct up
     * front makes every field deterministic regardless of address
     * reuse. */
    memset(ts, 0, sizeof(*ts));

    /* The base pointer addresses LEVEL 0, not the start of the allocation.
     * Those differ once a mip chain exists, because levels are packed
     * smallest-first and level 0 therefore sits at the HIGHEST offset -- the
     * hardware walks DOWNWARD from here to reach the smaller levels, deriving
     * their addresses from the layout rules rather than from a table. MESA
     * does exactly this: texture_base_pointer = bo->offset +
     * v3d_layer_offset(prsc, 0, layer), and v3d_layer_offset returns
     * slices[LEVEL 0].offset (v3dx_state.c). */
    ts->texture_base_pointer_rshift_6 = ((ULONG)tiledData + tex->levels[0].offset) >> 6;
    ts->flip_texture_y_axis = FALSE;

    /* Tell the TMU which levels it may select. Both stay 0 for an unmipped
     * texture (num_levels 1), which is what the memset above already gave us.
     * The base level is GL_TEXTURE_BASE_LEVEL's, never past the levels there
     * are; the top one GL_TEXTURE_MAX_LEVEL's, never past the last level in
     * memory nor below the base (MESA's last_level). The TMU decides between
     * the min and mag filter on the LOD the sampler below clamps, and only
     * then picks a level within these two -- GL 1.2's order, which a level
     * cap folded into the LOD clamp would not keep. */
    {
        ULONG base = (tex->base_level < tex->max_level_uploaded) ? (ULONG)tex->base_level
                                                                 : (ULONG)tex->max_level_uploaded;
        ULONG top  = (tex->max_level_gl < tex->max_level_uploaded) ? (ULONG)tex->max_level_gl
                                                                   : (ULONG)tex->max_level_uploaded;

        ts->base_level = base;
        ts->max_level  = (top > base) ? top : base;
    }
    ts->image_width_lo = tex->width & 0x3f;
    ts->image_width_hi = tex->width >> 6;
    ts->image_height = tex->height;
    ts->image_depth_lo = 1 & 0x3FF;
    ts->image_depth_hi = 1 >> 10;
    /* A cube map: six layers (MESA: image depth last_layer - first_layer + 1)
     * a cube_stride apart, which the TMU takes as the array stride; the base
     * pointer above is face 0's level 0, and TMUSCM picks the face. */
    if (tex->cube)
    {
        ts->image_depth_lo = 6;
        ts->array_stride_64_byte_aligned = tex->cube_stride >> 6;
    }
    /* A 3D texture: its depth, and level 0's slice size as the stride
     * between slices (MESA: cube_map_stride = slices[0].size for 3D); TMUR
     * carries r (drawext.c). */
    if (tex->dim3)
    {
        ts->image_depth_lo = tex->depth & 0x3FF;
        ts->image_depth_hi = tex->depth >> 10;
        ts->array_stride_64_byte_aligned =
            ((v3d_u32)tex->levels[0].padded_h * tex->levels[0].stride) >> 6;
    }
    /* A compressed texture's own BC format; every other is RGBA8. */
    ts->texture_type = tex->data_format ? tex->data_format : V3D_TEXTURE_DATA_FORMAT_RGBA8;
    ts->swizzle_r = v3d_SWIZZLE_RED;
    ts->swizzle_g = v3d_SWIZZLE_GREEN;
    ts->swizzle_b = v3d_SWIZZLE_BLUE;
    /* An RGB texture reads alpha 1. Uploads already store 255 there; a
     * framebuffer object's job stores whatever alpha was drawn. Only the RGB
     * base (V3D_TEXBASE_NOALPHA): INTENSITY and ALPHA textures carry their
     * alpha in the texel, as RGBA ones do, and a LUMINANCE one, never a
     * framebuffer object's target, is stored with 255. */
    ts->swizzle_a = (tex->no_alpha == V3D_TEXBASE_NOALPHA) ? v3d_SWIZZLE_ONE : v3d_SWIZZLE_ALPHA;

    /* As in MESA's v3dvx_image.c (v3dvx_pack TEXTURE_SHADER_STATE),
     * level_0_is_strictly_uif/level_0_xor_enable/level_0_ubpad/extended
     * must reflect the real tiling format, not stay zeroed -- without them
     * a UIF_XOR texture renders corrupted. MESA sets
     * level_0_is_strictly_uif for BOTH UIF_XOR and UIF_NO_XOR; this driver
     * deliberately narrows it to the UIF_XOR branch, so UIF_NO_XOR textures
     * are emitted with these bits at 0, level_0_ubpad included even when
     * their ub_pad is non-zero. Setting them there as MESA does changed no
     * sampled pixel of a 480x270 UIF_NO_XOR texture (ub_pad 4): the TMU pads
     * such a level on its own, which is why the uploads tile it with its
     * padded height (v3d_texture_tiling_h). Every other tiling_format's
     * emitted state also keeps these bits at 0. */
    if (tex->tiling_format == V3D_MEMORY_FORMAT_UIF_XOR)
    {
        ts->level_0_is_strictly_uif = TRUE;
        ts->level_0_xor_enable = TRUE;
        ts->level_0_ubpad = tex->ub_pad;
        ts->extended = TRUE;
    }

    swivel = (ULONG*)ts;
    swivel[0] = LE32(swivel[0]);
    swivel[1] = LE32(swivel[1]);
    swivel[2] = LE32(swivel[2]);
    swivel[3] = LE32(swivel[3]);
    swivel[4] = LE32(swivel[4]);

    /* Sampler state (from the author's earlier rpiv3d.library). filter/wrap
     * taken from the V3DTexture object instead of hardcoded.
     *
     * A *_MIPMAP min filter keeps its within-level filter: the test must
     * accept V3D_TEXFILTER_LINEAR_MIPMAP as well as V3D_TEXFILTER_LINEAR,
     * or GL_LINEAR_MIPMAP_NEAREST collapses to point sampling.
     *
     * The min and mag fields are driven independently, which is what GL
     * requires: the mag filter applies when magnifying, the min filter when
     * minifying. */
    minFilterNearest = (tex->min_filter == V3D_TEXFILTER_LINEAR ||
                        tex->min_filter == V3D_TEXFILTER_LINEAR_MIPMAP) ? 0 : 1;
    /* GL only permits GL_NEAREST/GL_LINEAR for the mag filter, so the
     * _MIPMAP arm here is defensive rather than reachable from a conformant
     * app -- but if one does pass it, linear is the honest reading. */
    magFilterNearest = (tex->mag_filter == V3D_TEXFILTER_LINEAR ||
                        tex->mag_filter == V3D_TEXFILTER_LINEAR_MIPMAP) ? 0 : 1;

    /* The border colour, decided before the record is claimed: one of its
     * own (FOLLOWS) puts the record on a 32-byte boundary, as MESA
     * allocates every sampler record that carries one. No wrap on the
     * border, or a standard colour, leaves the record exactly as it was. */
    borderMode = V3D_BORDER_COLOR_0000;
    if (tex->wrap_s == V3D_TEXWRAP_BORDER || tex->wrap_t == V3D_TEXWRAP_BORDER ||
        tex->wrap_r == V3D_TEXWRAP_BORDER)
        borderMode = v3d_texture_border(tex, borderWord);

    /* Same rule as v3d_texture_shader_state above -- capture the address
     * from the returned pointer, after the claim/possible growth. */
    AlignBuffer(context, (borderMode == V3D_BORDER_COLOR_FOLLOWS) ? 32 : 16);
    ss = (v3d_sampler_state*)v3d_cl_claim_fast(device, &context->state_mem[context->build_slot], &context->state_buf[context->build_slot], sizeof(v3d_sampler_state), &context->frame);
    *outTextureSamplerStateAddress = (ULONG)ss;

    /* Same as v3d_texture_shader_state above -- this struct has its own
     * set of never-explicitly-assigned bitfields (srgb_disable, fixed_bias,
     * wrap_i_border, wrap_r, and more further down), and the anisotropy and
     * border colour fields are assigned only when a texture asks for them.
     * Zero it up front for the same reason. */
    memset(ss, 0, sizeof(*ss));

    ss->mag_filter_nearest = magFilterNearest;
    ss->min_filter_nearest = minFilterNearest;
    /* Filtering BETWEEN levels. Left at the memset's 0 = linear, every
     * mipmapped texture would be silently promoted to trilinear regardless
     * of what the app asked for -- including GL_LINEAR_MIPMAP_NEAREST, which
     * only reads one level. This is the axis V3D_TEXFILTER_* cannot express;
     * see tex_GLMipFilterNearest. */
    ss->mip_filter_nearest = tex->mip_filter_nearest ? 1 : 0;
    ss->depth_compare_function = V3D_COMPARE_FUNC_NEVER;
    ss->wrap_s = (tex->wrap_s == V3D_TEXWRAP_REPEAT) ? V3D_WRAP_MODE_REPEAT :
                 (tex->wrap_s == V3D_TEXWRAP_CLAMP)  ? V3D_WRAP_MODE_CLAMP  : V3D_WRAP_MODE_BORDER;
    ss->wrap_t = (tex->wrap_t == V3D_TEXWRAP_REPEAT) ? V3D_WRAP_MODE_REPEAT :
                 (tex->wrap_t == V3D_TEXWRAP_CLAMP)  ? V3D_WRAP_MODE_CLAMP  : V3D_WRAP_MODE_BORDER;
    /* A cube map's GL_TEXTURE_WRAP_R, as MESA sets wrap_r from the sampler
     * state; a 2D texture's stays the memset's REPEAT. */
    if (tex->cube || tex->dim3)
        ss->wrap_r = (tex->wrap_r == V3D_TEXWRAP_REPEAT) ? V3D_WRAP_MODE_REPEAT :
                     (tex->wrap_r == V3D_TEXWRAP_CLAMP)  ? V3D_WRAP_MODE_CLAMP  : V3D_WRAP_MODE_BORDER;
    /* LOD clamp. With a real chain, open the range up to the levels that
     * actually exist -- anything narrower would lock sampling to one level and
     * defeat the point of having uploaded a chain.
     *
     * The no-chain arm must NOT pin both ends to 1.0. The hardware decides
     * between the min and the mag filter by whether the computed LOD is above
     * the base level, so a LOD pinned to exactly 1.0 reads as minification
     * ALWAYS -- and GL_TEXTURE_MAG_FILTER would do nothing for any texture
     * without a mip chain.
     *
     * MESA clamps the same case with MIN2(existing, 1.0/256.0) and says why:
     * the LOD must be held to the base level, but must still be allowed
     * "fractionally over the baselevel, so that the HW can decide between the
     * min and mag filters" (v3dx_state.c).
     *
     * Note MIN2, not assignment. A default GL sampler has min_lod 0, so MESA
     * ends up with min = 0 and max = 1/256 -- an ASYMMETRIC range. That
     * matters: only a range whose bottom reaches 0 permits the LOD to fall to
     * or below the base level, which is what magnification means and what
     * makes the hardware pick the mag filter. Setting BOTH ends to 1/256 does
     * not work: [1/256, 1/256] is just as unable to reach 0 as [1.0, 1.0].
     * The top of the range is what pins sampling to the base level; the
     * bottom must stay 0.
     *
     * A chain is used only under a MIPMAP min filter. GL_NEAREST and
     * GL_LINEAR minify from the base level alone (GL 1.1 section 3.8.8: the
     * mipmap filters are the ones that select a level), whatever levels have
     * been uploaded; the hardware has no "no mip filter", so the LOD is held
     * at the base level exactly as for a texture without a chain -- MESA does
     * the same for PIPE_TEX_MIPFILTER_NONE. Opened for any chain, a minified
     * GL_LINEAR texture read level 1 (GLBench tex.filter.nearest/linear). */
    if (tex->max_level_uploaded > 0 &&
        (tex->min_filter == V3D_TEXFILTER_NEAREST_MIPMAP || tex->min_filter == V3D_TEXFILTER_LINEAR_MIPMAP))
    {
        /* GL_SGIS_texture_lod's clamps, relative to the base level as the
         * TMU applies them (MESA's min/max_lod): the LOD stays within
         * [MIN_LOD, MAX_LOD]. Its top is also held to the levels there are
         * (the base level to the top one, as in ts), as before these clamps -- but
         * never below 1/256 when that range is one level, for the reason the
         * arm below gives: the hardware has to be able to tell minification
         * from magnification. A MIN_LOD past the range lifts the top with it;
         * the level picked is still held to ts->max_level. */
        /* From tex, NOT read back from ts: ts is byte-swapped above by now. */
        int   base = (tex->base_level < tex->max_level_uploaded) ? tex->base_level : tex->max_level_uploaded;
        int   top  = (tex->max_level_gl < tex->max_level_uploaded) ? tex->max_level_gl : tex->max_level_uploaded;
        float lo = 0.f;
        float hi = (top > base) ? (float)(top - base) : 1.f / 256.f;

        if ((float)tex->min_lod > lo) lo = (float)tex->min_lod;
        if ((float)tex->max_lod < hi) hi = (float)tex->max_lod;
        if (lo > 15.f) lo = 15.f;
        if (hi < lo) hi = lo;
        if (hi > 15.f) hi = 15.f;
        ss->min_level_of_detail = V3D_FLOAT_TO_U4_8(lo);
        ss->max_level_of_detail = V3D_FLOAT_TO_U4_8(hi);
    }
    else
    {
        ss->min_level_of_detail = V3D_FLOAT_TO_U4_8(0.f);
        ss->max_level_of_detail = V3D_FLOAT_TO_U4_8(1.f / 256.f);
    }

    /* GL_EXT_texture_filter_anisotropic, as MESA's v3dx_state.c sets it:
     * enabled above 1, capped at the smallest of 2x, 4x, 8x and 16x that
     * holds the value (3 is 4x, 5 is 8x, 9 is 16x). Nothing else changes, as
     * in MESA: the filters and the LOD clamps above stand, and the TMU's own
     * anisotropic filter picks the level and the samples. 1 (or 0, a
     * reallocated texture's memset) leaves both fields at the memset's 0. */
    if (tex->max_aniso > 1)
    {
        ss->anisotropy_enable = 1;
        ss->maximum_anisotropy = (tex->max_aniso > 8) ? 3 :
                                 (tex->max_aniso > 4) ? 2 :
                                 (tex->max_aniso > 2) ? 1 : 0;
    }
    if (borderMode != V3D_BORDER_COLOR_0000)
        ss->border_color_mode = borderMode;

    swivel24 = (UBYTE*)ss;
    temp = swivel24[3];
    swivel24[3] = swivel24[1];
    swivel24[1] = temp;

    swivel16 = (UWORD*)ss;
    swivel16[3] = LE16(swivel16[3]);

    /* The border colour's own four words, little-endian like the rest;
     * zero, as the memset left them, for every other mode. */
    if (borderMode == V3D_BORDER_COLOR_FOLLOWS)
    {
        swivel = (ULONG*)ss;
        swivel[2] = LE32(borderWord[0]);
        swivel[3] = LE32(borderWord[1]);
        swivel[4] = LE32(borderWord[2]);
        swivel[5] = LE32(borderWord[3]);
    }
}
