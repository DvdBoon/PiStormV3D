/*
 * (C) 2025-2026 Dennis van der Boon
 */

#ifndef V3D_SHADER_ASSEMBLER_H
#define V3D_SHADER_ASSEMBLER_H

#include "v3d_types.h"
#include "v3d_device.h"

/*
 * Public API for backend/hw/v3d_assembler.c (the ported QPU assembler,
 * backend/hw/v3d_assembler.h). This header is what the rest of
 * MiniGLV3D includes -- v3d_assembler.h itself (the ported library) is
 * an internal implementation detail, included only by v3d_assembler.c.
 */

/*
 * HOST-SIDE CAPACITIES, NOT HARDWARE CEILINGS. There is no GPU-side limit:
 * gl_EnsureShaders (draw.c) lays the shaders end to end and records each
 * offset in g_shader_offset, so a longer shader simply takes more bytes and
 * the next one starts after it.
 *
 * V3D_SHADER_MAX_INSTRUCTIONS is the longest ONE shader may be: it sizes the
 * validator's scratch (the unpacked instructions, 88 bytes each).
 * V3D_SHADER_POOL_INSTRUCTIONS is what ALL of them may take together: the
 * packed machine code of every variant goes, end to end, into one pool of that
 * many 8-byte instructions. Both buffers are allocated by
 * v3d_assemble_builtin_shaders and live only until gl_EnsureShaders has copied
 * the code to the GPU (v3d_free_builtin_shaders): nothing reads the host copy
 * after the upload, so the library keeps none of it. A shader past either cap
 * fails to assemble ("ran out of space") and v3d_assemble_builtin_shaders
 * returns FALSE -- loudly, at init, caught by shader_assembler_test. Without
 * the built-in shaders every draw but an extended one draws nothing, so adding
 * variants means adding up the pool (one instruction per assembly line,
 * splices included) against this cap.
 *
 * 31.0's 97 shaders totalled 5,091 instructions, the longest 209. The fixed
 * 256-instruction host buffers this replaces held 2,052 bytes a variant for
 * good: 199,044 for those 97, 242,136 for the 118 after GL_ADD, GL_DECAL
 * and the multitexture colour.
 */
#define V3D_SHADER_MAX_INSTRUCTIONS   1024
#define V3D_SHADER_POOL_INSTRUCTIONS 32768

typedef struct V3DAssembledShader {
    v3d_qpu_instruction* instructions; /* packed 64-bit QPU machine code in the pool, ready for byteswap64 + upload */
    int numInstructions;
} V3DAssembledShader;

/*
 * Named slots into v3d_shader_variants[]. The 3 base shaders
 * (fragment/vertex/coordinate, textured; derived from the mnemonics in
 * the author's earlier rpiv3d.library) come first.
 *
 * V3D_MAX_SHADER_VARIANTS IS A PRECISE COUNT, NOT HEADROOM -- the enum is
 * exactly full.
 *
 * ADDING A VARIANT REQUIRES THESE EDITS IN LOCKSTEP:
 *   1. the new enum entry.
 *   2. nothing for V3D_MAX_SHADER_VARIANTS: it is the enum's last entry and
 *      counts the ones above it (it sizes v3d_shader_variants[]).
 *   3. nothing, for the allocation. gl_EnsureShaders sums the variants'
 *      real sizes and allocates exactly that, so the buffer grows with the
 *      new variant on its own. No literal total needs bumping.
 *   4. g_shader_variant[] in draw.c, which maps a code slot to the variant
 *      that fills it. It is unsized, and a compile-time check there demands
 *      exactly one entry per variant; from the byte-swap pair on, slot n
 *      must hold variant n (V3D_SLOT; gl_EnsureShaders checks it once).
 *      gl_EnsureShaders itself needs nothing: it loops over that table,
 *      summing the real sizes to lay out and upload every slot.
 *   5. the v3d_assemble_one_shader call in v3d_assemble_builtin_shaders
 *      (v3d_assembler.c) that fills the entry -- without it the entry
 *      stays all-zero.
 * Only step 4's entry count is enforced at compile time; the rest is
 * maintained by hand.
 *
 * THERE IS NO SLOT STRIDE. The shaders are packed end to end and each one's
 * byte offset is recorded in draw.c's g_shader_offset, so a long shader cannot
 * reach the next variant's code.
 */
enum {
    V3D_SHADER_VARIANT_VERTEX_TEXTURED = 0,
    V3D_SHADER_VARIANT_COORDINATE_TEXTURED,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST,

    /* Smooth (GL_SMOOTH, per-vertex color) shading, untextured only --
     * see v3d_assembler.c's comment on g_vertex_shader_smooth_assembly/
     * g_fragment_shader_untextured_smooth_assembly for the design (a
     * vertex-stage variant carrying color instead of texcoord as its
     * varying payload; the COORDINATE stage is reused unchanged -- it
     * never touches texcoord/color varyings at all). */
    V3D_SHADER_VARIANT_VERTEX_SMOOTH,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH,

    /* Combined GL_MODULATE -- texture sampled, then multiplied by
     * per-vertex smooth color, in one draw call. Not just the textured
     * and smooth variants side by side: the vertex shader reads 9 input
     * words (3 position + 2 texcoord + 4 color), more than one 8-word VPM
     * sector, so draw.c sets vertex_shader_input_vpm_segment_size = 2 for
     * it. See v3d_assembler.c's comment on
     * g_vertex_shader_smooth_textured_assembly/
     * g_fragment_shader_textured_smooth_assembly for the design. */
    V3D_SHADER_VARIANT_VERTEX_SMOOTH_TEXTURED,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH,

    /* GL_FOG and GL_ALPHA_TEST, textured. Reuse VERTEX_TEXTURED/
     * COORDINATE_TEXTURED unchanged (neither needs a color varying, same
     * as flat/plain-textured) -- only new FRAGMENT shaders: the same
     * texture fetch and flat glColor multiply as FRAGMENT_TEXTURED_COLORMOD
     * below, followed by the fog-blend/alpha-discard math of the
     * untextured FOG/ALPHATEST variants above.
     * The untextured and textured variants alike read their fog
     * parameters, fog colour and alpha_ref as uniforms (glFogf/glFogfv/
     * glAlphaFunc-driven) -- see v3d_assembler.c's comments on
     * g_fragment_shader_textured_fog_assembly/textured_alphatest_assembly
     * for the full design. */
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST,

    /* Multitexture -- two independent bound textures (MAX_TEXUNIT==2)
     * sampled in one draw call and combined via GL_MODULATE (multiply).
     * Needs its OWN vertex shader (4 texcoord varyings, s0/t0/s1/t1,
     * instead of 2), without needing a color varying. COORDINATE_TEXTURED
     * is reused unchanged. See v3d_assembler.c's comments on
     * g_vertex_shader_multitexture_assembly/
     * g_fragment_shader_multitexture_assembly for the full design,
     * including the two-TMU-fetch thrsw pattern, which follows MESA's
     * compiler. */
    V3D_SHADER_VARIANT_VERTEX_MULTITEXTURE,
    V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE,

    /* GL_BLEND via SOFTWARE (shader-side) blend, untextured only. See
     * v3d_assembler.c's comment on
     * g_fragment_shader_untextured_blend_assembly for the full design
     * (reads the destination tile-buffer pixel itself via the QPU's
     * ldtlb signal, computes the classic SRC_ALPHA/ONE_MINUS_SRC_ALPHA
     * blend equation in-shader). Reuses VERTEX_TEXTURED/COORDINATE_
     * TEXTURED unchanged, same as the untextured fog/alphatest variants.
     * draw.c selects none of the software-blend (ldtlb) variants in this
     * enum, their _FOG forms included: a blended draw uses the plain
     * shader for its shape plus the hardware blend. */

    /* Variants that read a REAL per-vertex w instead of a hardcoded
     * w=1.0: selected for clip-space (Sutherland-Hodgeman-generated)
     * vertices, and for ordinary smooth+textured draws whose vertices
     * carry a real w or q (glVertex4f/glTexCoord4f) -- see
     * v3d_assembler.c's comments on g_coordinate_shader_clipspace_
     * assembly/g_vertex_shader_smooth_textured_clipspace_assembly for
     * the full design. Only the "combined" (smooth+textured) vertex
     * shape is covered here (the multitextured one follows below);
     * draw.c falls back to the w=1.0 shaders for any state these don't
     * cover. */
    V3D_SHADER_VARIANT_COORDINATE_CLIPSPACE,
    V3D_SHADER_VARIANT_VERTEX_SMOOTH_TEXTURED_CLIPSPACE,

    /* Same real-w handling, for multitextured+clip-space (see
     * v3d_assembler.c's comment on
     * g_vertex_shader_multitexture_clipspace_assembly). Reuses
     * COORDINATE_CLIPSPACE unchanged -- position-only, generic across
     * every variant. */
    V3D_SHADER_VARIANT_VERTEX_MULTITEXTURE_CLIPSPACE,

    /* GL_DECAL/GL_REPLACE combine modes for multitexture, plus
     * blend-aware counterparts of all 3 combine modes -- see
     * v3d_assembler.c's comments on g_fragment_shader_multitexture_
     * decal_assembly/g_fragment_shader_multitexture_replace_assembly/
     * g_fragment_shader_multitexture_{modulate,decal,replace}_blend_
     * assembly for the full design. Fragment-only --
     * VERTEX_MULTITEXTURE(_CLIPSPACE) covers every combine/blend
     * combination, since only the fragment stage differs between them. */
    V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_DECAL,
    V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_REPLACE,

    /* GL_GREATER alpha test. Same discard mechanism as the GEQUAL pair,
     * just the fcmp operand order swapped and the setmsf condition
     * flipped -- see v3d_assembler.c's comment on
     * g_fragment_shader_untextured_alphatest_greater_assembly for the
     * derivation. Fragment-only, same as the GEQUAL pair -- reuses
     * VERTEX_TEXTURED/COORDINATE_TEXTURED unchanged. */
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_GREATER,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_GREATER,

    /* Diagnostic variant, not selected by draw.c: byte-for-byte
     * g_fragment_shader_assembly (the plain flat FRAGMENT_TEXTURED
     * shader) plus 8 harmless no-op instructions
     * inserted at the same relative point the smooth+textured shader's 4
     * extra varying-read triplets sit -- a shader that matches the smooth
     * shader's instruction COUNT/timing exactly but not its CONTENT. See
     * v3d_assembler.c's comment on
     * g_fragment_shader_padded_flat_test_assembly. */

    /* Multitextured + SRC_ALPHA/INV_SRC_ALPHA translucency blend,
     * GL_MODULATE combine only. A direct splice of two existing pieces,
     * not new QPU design, same technique as
     * FRAGMENT_TEXTURED_SMOOTH_BLEND's own construction:
     *   1. g_fragment_shader_multitexture_modulate_blend_assembly's own
     *      2-TMU fetch + GL_MODULATE combine (produces rf7-10 = combined
     *      blue/green/red/alpha, its own additive blend tail stripped
     *      off after this point).
     *   2. g_fragment_shader_textured_blend_assembly's own glColor-alpha-
     *      uniform read + ldtlb dest-read + SRC_ALPHA/INV_SRC_ALPHA LERP +
     *      writeback, taken verbatim from the point where IT has rf7-rf10
     *      in the exact same blue/green/red/alpha shape. */

    /* The plain textured+flat case (not smooth, not multitextured, no
     * fog/alphatest): multiplies the texture sample by glColor's flat
     * color, the way the smooth path does per-vertex.
     * g_fragment_shader_assembly (FRAGMENT_TEXTURED) is a pure
     * texture-sample passthrough with NO color modulation at all. This
     * variant splices g_fragment_shader_textured_blend_assembly's own
     * texture-fetch + 4-uniform-color-multiply front section onto a plain
     * vfpack/thrsw ending (no ldtlb blend tail) -- see v3d_assembler.c's
     * comment on g_fragment_shader_textured_colormod_assembly. */
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD,

    /* src=ZERO, dst=INVSRCCOLOR (result = Cd*(1-Cs)),
     * textured+smooth+!multitextured. Same splice technique, same
     * VERTEX_SMOOTH_TEXTURED reuse as the DSTCOLOR family above. */

    /* src=DSTCOLOR, dst=SRCALPHA (result = Cd*(Cs+Cs.a)) -- the DSTCOLOR
     * family, with a dst factor not covered by the 4 above,
     * textured+smooth+!multitextured. Same splice technique, same
     * VERTEX_SMOOTH_TEXTURED reuse. */

    /* Two more factor pairs, src=ONE and src=INVSRCALPHA:
     *   ONE_INVSRCALPHA:      src=ONE,         dst=INVSRCALPHA
     *                         result = Cs + Cd*(1-Cs.a)
     *   INVSRCALPHA_SRCALPHA: src=INVSRCALPHA, dst=SRCALPHA
     *                         result = Cs*(1-Cs.a) + Cd*Cs.a
     * Same splice technique, same VERTEX_SMOOTH_TEXTURED reuse as the
     * rest of this family. */

    /* GL_ALPHA_TEST (GL_GREATER) combined with GL_SMOOTH shading,
     * textured -- see v3d_assembler.c's comment on
     * g_fragment_shader_textured_smooth_alphatest_greater_assembly.
     * draw.c's flat `alphatest` predicate requires !smooth, so smooth
     * draws need shaders of their own. */
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_GREATER,

    /* Same shape, GL_GEQUAL. */
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST,

    /*
     * REMAINING alpha_func VARIANTS: GL_NEVER, GL_LESS, GL_EQUAL, GL_LEQUAL
     * and GL_NOTEQUAL (GL_GEQUAL and GL_GREATER are above).
     *
     * Derivation (see each shader's own comment in v3d_assembler.c):
     * FCMP only computes a >=-style comparison -- `fcmp.pushc -, X, Y` sets
     * IFA true when Y >= X. That gives all four inequalities from two
     * operand orders x two setmsf conditions:
     *
     *   fcmp(rf15,rf10) IFA<=>alpha>=ref  + setmsf.ifna -> keep alpha>=ref  GEQUAL
     *   fcmp(rf15,rf10)                   + setmsf.ifa  -> keep alpha< ref  LESS
     *   fcmp(rf10,rf15) IFA<=>alpha<=ref  + setmsf.ifa  -> keep alpha> ref  GREATER
     *   fcmp(rf10,rf15)                   + setmsf.ifna -> keep alpha<=ref  LEQUAL
     *
     * EQUAL/NOTEQUAL need an equality flag instead, which the ported
     * assembler supports (pf_names[] in v3d_assembler.h lists
     * .pushz/.pushn/.pushc). `fcmp.pushz` matches MESA's own lowering for
     * nir_op_feq32/fneu32 (nir_to_vir.c ntq_emit_comparison), which
     * likewise uses FCMP+PUSHZ and inverts the cond for not-equal rather
     * than emitting a subtract.
     *
     * GL_NEVER discards unconditionally, so it needs no comparison at all --
     * just a bare `setmsf -, 0`. It is a real shader rather than a
     * draw-call skip because it is correct and uniform with the rest of the
     * family, not because it is observably different: every alphatest
     * variant carries a `tlbu` passthrough Z write, and draw.c sets
     * turn_off_early_z_test AND fragment_shader_does_z_writes for every
     * draw where (alphatest || smooth_alphatest). Discarded fragments
     * therefore write no depth, so a discard-everything shader and a
     * skipped draw produce the same buffer.
     *
     * READ THIS BEFORE ADDING A VARIANT: any new discard-capable shader
     * reached by those predicates MUST carry the `or tlbu, rf10, rf10 ; nop`
     * write, placed after the last `setmsf` and before the first `vfpack tlb`.
     * The flag and the instruction must stay in lockstep -- setting the flag
     * for a shader without the write means NO depth is written at all. The
     * assembler CANNOT catch a mistake here: the three TLB-Z ordering rules,
     * including SETMSF_AFTER_TLB_Z_WRITE, are dead code in this port (the
     * is_tlb_z_write tracking is commented out in v3d_assembler.h).
     *
     * GL_ALWAYS gets no variant here by design: it is exactly "alpha test
     * disabled", handled in draw.c by clearing the alphatest/smooth_alphatest
     * predicates themselves so the whole sibling family of uniform-stream
     * guards stays in lockstep with frag_code_offset (changing only the
     * shader selection there would desynchronise the fragment uniform
     * stream from frag_code_offset).
     *
     * Same 3-shape scope as the GEQUAL/GREATER families (flat untextured,
     * flat textured, textured+smooth).
     */
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_NEVER,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_NEVER,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_NEVER,

    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_LESS,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_LESS,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_LESS,

    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_EQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_EQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_EQUAL,

    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_LEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_LEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_LEQUAL,

    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_NOTEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_NOTEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_NOTEQUAL,

    /* Combined fog + alpha test, slots 62..75. Fourteen variants: 7
     * compare functions x 2 shapes (untextured, textured); the
     * textured+smooth shape is in the smooth fog group below. */
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST,

    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_GREATER,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_GREATER,

    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_LESS,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_LESS,

    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_EQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_EQUAL,

    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_LEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_LEQUAL,

    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_NOTEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_NOTEQUAL,

    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_NEVER,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_NEVER,

    /* Smooth fog, slots 76..84. Nine variants: untextured, textured, and
     * textured with each of the seven alpha compare functions. The untextured
     * smooth alphatest variants are the group at the end of this enum. */
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG,

    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_GREATER,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_LESS,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_EQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_LEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_NOTEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_NEVER,

    /* Multitexture fog, slots 85..87. Only the env modes that do NOT
     * software-blend. The blending multitexture variants are absent on
     * purpose: fog must reach the SOURCE colour before a blend reads the
     * destination, so those need the fog block mid-shader, not before the
     * vfpacks -- they are in the software-blend fog group below. */
    V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_FOG,
    V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_DECAL_FOG,
    V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_REPLACE_FOG,

    /* THE TWO LIT VERTEX SHADERS, code slots 64 and 65. They are VERTEX
     * shaders declared among the fragment ones, which is placement and nothing
     * more: a code slot is type-agnostic, because draw.c holds the fragment
     * and vertex code addresses as two independent fields, so a reclaimed
     * fragment slot hosts a vertex shader perfectly well.
     *
     * They occupy RECLAIMED slots rather than appended ones, and that
     * is the whole trick: the enum count stays 114, so
     * V3D_MAX_SHADER_VARIANTS below never moves and not one offset
     * literal in the 193-literal dispatch chain is renumbered. See the
     * derivation comment on the arrays themselves in v3d_assembler.c. */
    V3D_SHADER_VARIANT_VERTEX_LIT,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED,
    /* Software-blend fog, slots 90..101. Fog goes in BEFORE the first
     * ldtlb in these -- GL applies fog to the fragment and blends
     * afterwards, so fogging the blended result would fog the destination's
     * contribution too. Only the variants whose blend math leaves rf11-rf19
     * alone and finishes the source colour before the first ldtlb are here;
     * the other eight need different scratch registers and are in the next
     * two groups. */

    /* Register-constrained blend fog, slots 102..106. These five use
     * rf11-rf19 for their own blend math, so each carries a fog block on
     * registers allocated from its own unused set instead of the shared one. */

    /* Untextured flat blend fog, slots 107..109. */

    /* Smooth points, slots 110..113: GL_POINT_SMOOTH for the four
     * base shapes (untextured/textured x flat/smooth colour). They read the
     * point coordinate as implicit varyings, so draw.c pairs them with a
     * shader record that enables those -- see v3d_assembler.c. */
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_POINT_SMOOTH,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_POINT_SMOOTH,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_POINT_SMOOTH,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_POINT_SMOOTH,

    /* Untextured smooth alpha test: seven compare functions without fog, then
     * seven with. They are what lets `lit` cover alpha test -- a lit
     * draw's fragment stage is smooth, so an untextured lit draw with the alpha
     * test on would otherwise have no shader to reach. */
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_GREATER,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_LESS,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_EQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_LEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_NOTEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_NEVER,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_GREATER,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_LESS,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_EQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_LEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_NOTEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_NEVER,

    /* Lit with a REAL per-vertex w. The lit twin of
     * VERTEX_SMOOTH_TEXTURED_CLIPSPACE, derived from VERTEX_LIT_TEXTURED by
     * reading w from the VPM and shifting every later input index by one.
     * Appended, so no existing ordinal moves. */
    V3D_SHADER_VARIANT_VERTEX_LIT_REALW,

    /* Lit MULTITEXTURE, both stages. The vertex shader is VERTEX_LIT_TEXTURED
     * plus unit 1's texcoord pair; the fragment shader is
     * FRAGMENT_MULTITEXTURE plus the lit colour as four varyings, which that
     * path has no input for at all. MODULATE only: decal and the fogged
     * combines need their own and have none. */
    V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE,
    V3D_SHADER_VARIANT_FRAGMENT_LIT_MULTITEXTURE,

    /* GL_COLOR_MATERIAL: one twin per lit vertex shape. The colour
     * attribute record comes back and each term gains its K1 half.
     * No fragment twin -- the lit colour already arrives as varyings. */
    V3D_SHADER_VARIANT_VERTEX_LIT_COLORMATERIAL,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_COLORMATERIAL,
    V3D_SHADER_VARIANT_VERTEX_LIT_REALW_COLORMATERIAL,
    V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_COLORMATERIAL,

    /* GL_BLEND and GL_ADD on unit 0, for the two base textured shapes.
     * The other modes need no shader: GL_MODULATE is the combine these
     * hosts already compute, and REPLACE and DECAL are faked by feeding
     * white as the primary colour (draw.c, replace_white). */
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD_ENVADD,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD_ENVBLEND,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVBLEND,

    /* The byte-order-swapping vertex/coordinate pair: the same two base
     * shaders, each reversing its VPM inputs so a record can point at
     * 68k-native vertex data with no CPU swap. Appended rather than
     * reclaimed -- no slot is free -- so these two are the only indices
     * above 94 and no existing offset literal moves. */
    V3D_SHADER_VARIANT_VERTEX_BESWAP,
    V3D_SHADER_VARIANT_COORDINATE_BESWAP,

    /* GL_ADD on texture unit 1 (EXT_texture_env_add), without and with fog.
     * Appended for the same reason as the byteswap pair: no existing index
     * moves. */
    V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_ADD,
    V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_ADD_FOG,

    /* GL_DECAL on unit 0 for a texture with alpha, the two base textured
     * shapes (the envadd pair's twins). */
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD_ENVDECAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVDECAL,

    /* GL_ADD on unit 0 under the alpha test, flat textured: one per compare
     * function, the textured alpha-test shaders with the GL_ADD combine
     * (assembled from them at init, v3d_assembler.c). */
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST,           /* GEQUAL */
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_GREATER,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_LESS,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_EQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_LEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_NOTEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_NEVER,
    /* The same for the smooth textured shape: the smooth GL_ADD shader with
     * each smooth alpha-test shader's threshold read and discard. */
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST,    /* GEQUAL */
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_GREATER,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_LESS,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_EQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_LEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_NOTEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_NEVER,

    /* An unlit multitextured draw with a vertex colour (GL: unit 0 modulates
     * the primary colour): the multitexture vertex shader with a colour
     * passthrough, paired with FRAGMENT_LIT_MULTITEXTURE, which reads the
     * colour as four varyings; and that fragment shader with the GL_GREATER
     * alpha test, for a multitextured draw under the alpha test. */
    V3D_SHADER_VARIANT_VERTEX_MULTITEXTURE_COLOUR,
    V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_COLOUR_ALPHATEST_GREATER,
    /* The same alpha test without the colour, for a multitextured draw in
     * white: the colourless shader's four varyings. */
    V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_ALPHATEST_GREATER,
    /* The multi-light vertex shaders: VERTEX_LIT and VERTEX_LIT_TEXTURED's
     * eye-space part, then one light block per light (2, 4, 8), spliced at
     * assembly time (v3d_assemble_multilight). */
    V3D_SHADER_VARIANT_VERTEX_LIT_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_N8,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_N8,
    /* A lit textured GL_MODULATE draw under GL_SEPARATE_SPECULAR_COLOR: the
     * single-light lit vertex shader with the specular as three more varyings, and the
     * smooth textured fragment shader adding them after the texture. */
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_SEPSPEC,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_SEPSPEC,

    /* The multi-light shaders' spot twins, for a draw with at least one spot
     * light: the same splice with a light block that also works out the spot factor
     * (v3d_assemble_multilight, spot set). */
    V3D_SHADER_VARIANT_VERTEX_LIT_SPOT_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_SPOT_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_SPOT_N8,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_SPOT_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_SPOT_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_SPOT_N8,

    /* The skinned shaders (GL_ARB_vertex_blend / GL_ARB_matrix_palette):
     * smooth, smooth textured, and their coordinate shader. */
    V3D_SHADER_VARIANT_VERTEX_SMOOTH_SKIN,
    V3D_SHADER_VARIANT_VERTEX_SMOOTH_TEXTURED_SKIN,
    V3D_SHADER_VARIANT_COORDINATE_SKIN,

    /* The multi-light shaders' local-viewer twins, for a draw under
     * GL_LIGHT_MODEL_LOCAL_VIEWER: the spot splice with the view direction
     * worked out per vertex (v3d_assemble_multilight, kind 2). */
    V3D_SHADER_VARIANT_VERTEX_LIT_LOCAL_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_LOCAL_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_LOCAL_N8,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_LOCAL_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_LOCAL_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_LOCAL_N8,

    /* The real-w and two-unit multitexture lit shapes' multi-light shaders:
     * their eye-space parts with the spot and local-viewer light blocks
     * (v3d_assemble_multilight_pre). v3d_assemble_all assembles them from a
     * table, in this order. */
    V3D_SHADER_VARIANT_VERTEX_LIT_REALW_SPOT_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_REALW_SPOT_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_REALW_SPOT_N8,
    V3D_SHADER_VARIANT_VERTEX_LIT_REALW_LOCAL_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_REALW_LOCAL_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_REALW_LOCAL_N8,
    V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_SPOT_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_SPOT_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_SPOT_N8,
    V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_LOCAL_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_LOCAL_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_LOCAL_N8,

    /* Counts the entries above: no literal to keep in step, so two appends
     * merged from different changes cannot leave it short. */
    V3D_MAX_SHADER_VARIANTS
};

/*
 * Where each assembled shader variant is: its machine code (in the pool, see
 * above) and its length. Defined once in v3d_assembler.c. Valid between a
 * successful v3d_assemble_builtin_shaders and v3d_free_builtin_shaders; all
 * zero outside that.
 */
extern V3DAssembledShader v3d_shader_variants[V3D_MAX_SHADER_VARIANTS];

/*
 * Assembles the built-in shaders via the ported QPU assembler, into a pool
 * allocated here, and points v3d_shader_variants[] at them. Returns TRUE on
 * success, FALSE if the buffers cannot be allocated or any shader fails to
 * assemble/pack/validate (details go to D()/kprintf, matching rpiv3d.library's
 * own v3d_assemble() error reporting); on FALSE nothing stays allocated.
 * After a TRUE, the caller frees the pool with v3d_free_builtin_shaders once it
 * has copied the code where it needs it (gl_EnsureShaders: to the GPU).
 */
int v3d_assemble_builtin_shaders(V3DDevice* device);
void v3d_free_builtin_shaders(V3DDevice* device);

/*
 * RUN-TIME GENERATED SHADERS: the extended texture path (drawext.c).
 *
 * A draw the variants above cannot express -- a texture unit above 1,
 * GL_COMBINE (GL_ARB_texture_env_combine, _dot3, _crossbar) on any unit, or a
 * user clip plane -- gets a vertex and fragment shader written for its state: per enabled
 * unit one TMU lookup and its combine arithmetic, then the fog, alpha-test and
 * TLB pieces the hand-written fragment shaders use. The text goes through the
 * same assembler and validator as the built-in shaders. draw.c caches the code
 * per context, keyed on V3DGenKey, so a key is assembled once.
 *
 * EVERY UNIT IS A COMBINER. draw.c turns GL_MODULATE, GL_REPLACE, GL_DECAL,
 * GL_BLEND and GL_ADD into the combine functions and sources that give GL
 * 1.3's table 3.22 for the texture's base format, so the generator knows one
 * kind of unit. A unit that is off (disabled, or no complete texture) has
 * env OFF and every other field zero: no lookup, no varying, no arithmetic.
 *
 * THE KEY IS COMPARED AS BYTES, so draw.c zeroes it first and leaves every
 * field a unit does not use at zero (the arguments past the function's count,
 * the alpha half of a DOT3_RGBA unit).
 */
#define V3D_GEN_UNITS 4

enum { V3D_GEN_ENV_OFF = 0, V3D_GEN_ENV_COMBINE };
/* The texture target: 2D (two coordinates, TMUT then TMUS), or the cube map
 * (three -- s, t, r, a direction the TMU picks the face from -- TMUT, TMUR,
 * then TMUSCM, the cube map's trigger, as MESA's v3d_tex.c writes them). The
 * lookup and the coordinate varyings are the only code that differs: three
 * varyings a cube unit, two a 2D one, in unit order; a cube lookup's three TMU
 * writes count against the FIFO (see the batches). A 3D texture takes s, t, r
 * as a cube map does, triggered by TMUS (MESA's v3d_tex.c). */
enum { V3D_GEN_TARGET_2D = 0, V3D_GEN_TARGET_CUBE, V3D_GEN_TARGET_3D };
enum {
    V3D_GEN_COMB_REPLACE = 0,
    V3D_GEN_COMB_MODULATE,
    V3D_GEN_COMB_ADD,
    V3D_GEN_COMB_ADD_SIGNED,
    V3D_GEN_COMB_INTERPOLATE,
    V3D_GEN_COMB_SUBTRACT,
    V3D_GEN_COMB_DOT3_RGB,   /* RGB function only */
    V3D_GEN_COMB_DOT3_RGBA   /* RGB function only; the alpha half is then unused */
};
/* Sources. TEXTURE is the unit's own texel; TEXTURE0 + n unit n's
 * (GL_ARB_texture_env_crossbar), which GL leaves undefined when unit n is off
 * -- the generator then reads the unit's own. */
enum {
    V3D_GEN_SRC_TEXTURE = 0,
    V3D_GEN_SRC_CONSTANT,
    V3D_GEN_SRC_PRIMARY,
    V3D_GEN_SRC_PREVIOUS,
    V3D_GEN_SRC_TEXTURE0
};
enum {
    V3D_GEN_OP_COLOR = 0,
    V3D_GEN_OP_ONE_MINUS_COLOR,
    V3D_GEN_OP_ALPHA,
    V3D_GEN_OP_ONE_MINUS_ALPHA
};
/* Where the primary colour comes from: four uniform words (an unlit GL_FLAT
 * draw: backend.fixed_color, as the flat textured shaders take it), or four
 * varyings after the texture coordinates (smooth, or lit). */
enum { V3D_GEN_COLOUR_UNIFORM = 0, V3D_GEN_COLOUR_VARYING };

typedef struct V3DGenUnit {
    v3d_u8 env;          /* V3D_GEN_ENV_* */
    v3d_u8 target;       /* V3D_GEN_TARGET_* */
    v3d_u8 alpha_base;   /* the texture is GL_ALPHA (stored 1,1,1,A): its RGB reads 0 in a combine */
    v3d_u8 comb_rgb;     /* V3D_GEN_COMB_* */
    v3d_u8 comb_alpha;   /* V3D_GEN_COMB_REPLACE..SUBTRACT */
    v3d_u8 scale_rgb;    /* 1, 2 or 4 */
    v3d_u8 scale_alpha;
    v3d_u8 src_rgb[3];   /* V3D_GEN_SRC_* */
    v3d_u8 op_rgb[3];    /* V3D_GEN_OP_* */
    v3d_u8 src_alpha[3];
    v3d_u8 op_alpha[3];  /* V3D_GEN_OP_ALPHA or _ONE_MINUS_ALPHA */
    v3d_u8 pad;
} V3DGenUnit;

typedef struct V3DGenKey {
    V3DGenUnit unit[V3D_GEN_UNITS];
    v3d_u8 colour;       /* V3D_GEN_COLOUR_* */
    v3d_u8 fog;          /* 1: GL_FOG, the eleven words the fog shaders read */
    v3d_u8 alpha_func;   /* 0: no alpha test; else V3D_ALPHAFUNC_* + 1 (never ALWAYS) */
    v3d_u8 lit;          /* 0 unlit; 1 the one-light shader; 2, 4, 8 the multi-light tiers */
    v3d_u8 real_w;       /* a four-component position (the real-w shaders' input) */
    v3d_u8 local;        /* lit 2, 4, 8: the local-viewer tail and light blocks */
    v3d_u8 clip;         /* enabled user clip planes, 0-6: the vertex shader writes one
                          * distance each, after the colour; the fragment shader
                          * discards where one is negative. Allowed with no unit. */
    v3d_u8 flags;        /* V3D_GEN_F_* */
    v3d_u8 logicop;      /* 0 none; else GL's op less GL_CLEAR, plus 1 (1 CLEAR ... 4 COPY ...
                          * 16 SET): the fragment shader ends with it, the destination
                          * read from the tile buffer. Allowed with no unit. */
    v3d_u8 pad[3];
} V3DGenKey;

/* The built-in shapes a key can take on (flags), each the variant path's own:
 * COLMAT  lit 1: GL_COLOR_MATERIAL, the colour read after the normal and the
 *         45-word tail;
 * SPOT    lit 2, 4, 8 without local: the spot twins' tail and light blocks;
 * SEPSPEC lit 1, unit 0 in GL_MODULATE alone: the secondary colour, added
 *         after the texture;
 * POINT   GL_POINT_SMOOTH, unit 0 at most: the disc, from the implicit point
 *         coordinate, its size a fragment uniform;
 * SKIN    unlit, a colour, unit 0 at most, with a clip plane, the logic op
 *         or the stipple: the skinned vertex shader, its 47 words then the
 *         planes in eye space;
 * STIPPLE a polygon with GL_POLYGON_STIPPLE: the fragment shader opens by
 *         loading its window row's 32 bits from memory and discards where
 *         its pixel's bit is 0. Allowed with no unit, never with POINT. */
#define V3D_GEN_F_COLMAT  0x01
#define V3D_GEN_F_SPOT    0x02
#define V3D_GEN_F_SEPSPEC 0x04
#define V3D_GEN_F_POINT   0x08
#define V3D_GEN_F_SKIN    0x10
#define V3D_GEN_F_STIPPLE 0x20

/*
 * THE FRAGMENT UNIFORM STREAM is the generator's to decide, so it describes
 * it: fu[] lists, in read order, what each word is. draw.c writes the words
 * in that order. The vertex stream is the built-in shaders': the clip planes,
 * v3d_my_uniforms, then for a lit draw the tail of its tier (45 words with
 * colour material, 26 + 20 a light for the spot and local-viewer blocks); a
 * skinned one is the skinned shaders' 47 words, then the planes.
 */
#define V3D_GEN_U_TMU_P0     0x00   /* + unit: TMU config parameter 0 */
#define V3D_GEN_U_TMU_P1     0x08   /* + unit: TMU config parameter 1 */
#define V3D_GEN_U_COLOUR     0x10   /* + channel: the flat primary colour */
#define V3D_GEN_U_ENVCOLOUR  0x20   /* + unit * 4 + channel: GL_TEXTURE_ENV_COLOR */
#define V3D_GEN_U_FOG        0x30   /* + word: eye U0..U2, A B C D M, fog r g b */
#define V3D_GEN_U_ALPHAREF   0x40
#define V3D_GEN_U_TLBCFG     0x41   /* the passthrough depth write's config word */
#define V3D_GEN_U_POINTSIZE  0x42   /* a smooth point's size (glPointSize) */
#define V3D_GEN_U_STIPPLE    0x43   /* the GPU address of the 32 stipple rows,
                                     * row (hardware y & 31), little-endian */
#define V3D_GEN_MAX_UNIFORMS 64

typedef struct V3DGenProgram {
    int    frag_count;     /* instructions, at code[0] */
    int    vert_count;     /* instructions, at code[frag_count] */
    int    coord_count;    /* instructions, after the vertex shader: the built-in
                            * coordinate shader for the position record (real w or not),
                            * so a program needs nothing from the shader pool */
    v3d_u8 nvary;          /* varyings the fragment shader reads: 2 a 2D unit, 3 a cube unit, then the colour,
                            * the secondary colour's three (SEPSPEC), fillers, then a clip distance a plane */
    v3d_u8 colour_vary;    /* index of the first colour varying, or 0xFF */
    v3d_u8 in_words;       /* vertex shader input words: position, texcoords, colour or normal (and colour), weights */
    v3d_u8 out_words;      /* vertex shader output words: 4 + the varyings */
    v3d_u8 zwrite;         /* the fragment shader carries the tlbu depth write */
    v3d_u8 nfu;            /* entries in fu[] */
    v3d_u8 fu[V3D_GEN_MAX_UNIFORMS];
} V3DGenProgram;

/*
 * Writes and assembles the program for `key` into code[] (capacity
 * instructions): the fragment, vertex and coordinate shaders. Returns TRUE
 * (1) on success; FALSE (0) for a key it cannot express or a shader the
 * assembler or validator refuses (logged with D()), which the same key will
 * meet again; -1 when its working memory could not be had, which may pass --
 * the caller may try the key again later. Uses the assembler's statics: the
 * caller holds the shader lock (draw.c, d_ShaderLock).
 */
int v3d_gen_program(V3DDevice* device, const V3DGenKey* key, V3DGenProgram* out,
                    v3d_qpu_instruction* code, int capacity);

/*
 * GL 1.1's environments as combiners: fills `u` (env COMBINE, scales 1) with
 * the functions and sources that give GL 1.3 table 3.22 for a texture of base
 * format `base` (V3DTexture.no_alpha, V3D_TEXBASE_*). The texture's stored
 * texels are what that table's columns read -- (1,1,1,A) for ALPHA, A = 1 for
 * RGB and LUMINANCE -- except where a column takes the fragment's value
 * instead, which is chosen here. DECAL is GL's for RGB and RGBA (undefined
 * for the rest).
 */
enum {
    V3D_GEN_CLASSIC_MODULATE = 0,
    V3D_GEN_CLASSIC_REPLACE,
    V3D_GEN_CLASSIC_DECAL,
    V3D_GEN_CLASSIC_BLEND,
    V3D_GEN_CLASSIC_ADD
};
void v3d_gen_classic(V3DGenUnit* u, int mode, int base);

/*
 * TEST-ONLY, AND NOT IN THE DRIVER. Everything below exists for
 * shader_assembler_test and is compiled only when MGLV3D_ASSEMBLE_REPORT is
 * defined -- the demo build script's --assembler-report option compiles
 * v3d_assembler.c a second time with that flag and links it ahead of the
 * archive. The library carries none of it.
 *
 * What it buys: the test links the no-logging archive, where D() is gone, so a
 * failure there otherwise gives a bare FALSE with nothing to name. And with
 * v3d_assemble_report_all set, assembly carries on past a failure and records
 * each one, so a run lists every broken shader instead of only the first --
 * v3d_assemble_builtin_shaders then returns TRUE even though shaders failed, so
 * check v3d_assemble_failures, not the return value. The driver always stops at
 * the first, which is the only thing it can sensibly do.
 */
#ifdef MGLV3D_ASSEMBLE_REPORT
extern const char* v3d_assemble_error_shader;   /* the most recent failure */
extern const char* v3d_assemble_error_what;
extern const char* v3d_assemble_error_text;
extern int         v3d_assemble_error_index;    /* -1 until something fails */

#define V3D_ASSEMBLE_MAX_FAILURES 16

extern int         v3d_assemble_report_all;     /* caller sets this to collect all */
extern int         v3d_assemble_failures;       /* how many failed, may exceed the array */
extern const char* v3d_assemble_failed_name[V3D_ASSEMBLE_MAX_FAILURES];
extern const char* v3d_assemble_failed_what[V3D_ASSEMBLE_MAX_FAILURES];
extern const char* v3d_assemble_failed_text[V3D_ASSEMBLE_MAX_FAILURES];
extern int         v3d_assemble_failed_index[V3D_ASSEMBLE_MAX_FAILURES];

/*
 * Assemble one shader the driver does not carry, into the pool (the caller's
 * V3DAssembledShader points there; free it with v3d_free_builtin_shaders).
 * shader_assembler_test uses this for the textured fragment
 * shader: it is the only shader with checked-in known-good machine code
 * (a demo header, copied from rpiv3d.library, so it predates this assembler),
 * but no selector reaches it, so its assembly text lives with the test.
 */
int v3d_assemble_shader(V3DDevice* device, const char* name,
                        const char** assemblyLines, int numAssemblyLines,
                        V3DAssembledShader* out);

/* Called by v3d_gen_program with each generated shader's text before it is
 * assembled (stage "fragment" or "vertex"), when set: the host checks
 * simulate the generated arithmetic from it. */
extern void (*v3d_gen_dump)(const char* stage, const char** lines, int n);

#endif /* MGLV3D_ASSEMBLE_REPORT */

#endif /* V3D_SHADER_ASSEMBLER_H */
