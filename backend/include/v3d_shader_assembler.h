/*
 * (C) 2025-2026 Dennis van der Boon
 */

#ifndef V3D_SHADER_ASSEMBLER_H
#define V3D_SHADER_ASSEMBLER_H

#include "v3d_types.h"
#include "v3d_device.h"

/*
 * Public API for backend/hw/v3d_assembler.c (the QPU assembler,
 * backend/hw/v3d_assembler.h). This header is what the rest of
 * MiniGLV3D includes -- v3d_assembler.h itself is an internal
 * implementation detail, included only by v3d_assembler.c.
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
 * returns FALSE; the library reports nothing, shader_assembler_test names the
 * shader. Without the built-in shaders every draw but an extended one draws
 * nothing.
 */
#define V3D_SHADER_MAX_INSTRUCTIONS   1024
#define V3D_SHADER_POOL_INSTRUCTIONS 32768

typedef struct V3DAssembledShader {
    v3d_qpu_instruction* instructions; /* packed 64-bit QPU machine code in the pool, ready for byteswap64 + upload */
    int numInstructions;
} V3DAssembledShader;

/*
 * Named slots into v3d_shader_variants[]. The 3 base shaders (vertex and
 * coordinate textured, fragment untextured) come first.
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
     * including the two-TMU-fetch thrsw pattern. */
    V3D_SHADER_VARIANT_VERTEX_MULTITEXTURE,
    V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE,

    /* Variants that read a REAL per-vertex w instead of a hardcoded
     * w=1.0: selected for smooth+textured draws whose vertices
     * carry a real w or q (glVertex4f/glTexCoord4f) -- see
     * v3d_assembler.c's comments on g_coordinate_shader_clipspace_
     * assembly/g_vertex_shader_smooth_textured_clipspace_assembly for
     * the full design. Only the "combined" (smooth+textured) vertex
     * shape is covered; draw.c falls back to the w=1.0 shaders for any
     * state these don't cover. */
    V3D_SHADER_VARIANT_COORDINATE_CLIPSPACE,
    V3D_SHADER_VARIANT_VERTEX_SMOOTH_TEXTURED_CLIPSPACE,

    /* The skinned draws' coordinate shader (see VERTEX_SMOOTH_SKIN below).
     * Selected by name only, so it can hold this slot without moving the
     * literal slot numbers draw.c selects the shaders after it by. */
    V3D_SHADER_VARIANT_COORDINATE_SKIN,

    /* GL_DECAL/GL_REPLACE combine modes for multitexture -- see
     * v3d_assembler.c's comments on g_fragment_shader_multitexture_
     * decal_assembly/g_fragment_shader_multitexture_replace_assembly
     * for the full design. Fragment-only --
     * VERTEX_MULTITEXTURE(_CLIPSPACE) covers every combine mode, since
     * only the fragment stage differs between them. */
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

    /* The plain textured+flat case (not smooth, not multitextured, no
     * fog/alphatest): multiplies the texture sample by glColor's flat
     * color, the way the smooth path does per-vertex. This variant is a
     * texture fetch and 4-uniform-color multiply with a plain vfpack/thrsw
     * ending -- see v3d_assembler.c's comment on
     * g_fragment_shader_textured_colormod_assembly. */
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD,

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
     * EQUAL/NOTEQUAL need an equality flag instead, which the
     * assembler supports (pf_names[] in v3d_assembler.h lists
     * .pushz/.pushn/.pushc): FCMP+PUSHZ, with the cond inverted for
     * not-equal rather than emitting a subtract.
     *
     * GL_NEVER discards unconditionally, so it needs no comparison at all --
     * just a bare `setmsf -, 0`. It is a real shader rather than a
     * draw-call skip because it is correct and uniform with the rest of the
     * family, not because it is observably different: every alphatest
     * variant carries a `tlbu` passthrough Z write, and draw.c sets
     * turn_off_early_z_test AND fragment_shader_does_z_writes for every
     * draw where (alphatest || smooth_alphatest || smooth_point ||
     * smooth_shape_alphatest || mtalphatest). Discarded fragments
     * therefore write no depth, so a discard-everything shader and a
     * skipped draw produce the same buffer.
     *
     * Every discard-capable shader those predicates reach carries the
     * `or tlbu, rf10, rf10 ; nop` write, after the last `setmsf` and before
     * the first `vfpack tlb`: with the flag set and no write, NO depth is
     * written at all. The assembler does not check this: the three TLB-Z
     * ordering rules, including SETMSF_AFTER_TLB_Z_WRITE, never fire (the
     * is_tlb_z_write tracking is commented out in v3d_assembler.h).
     *
     * GL_ALWAYS has no variant: it is exactly "alpha test disabled",
     * handled in draw.c by clearing the alphatest/smooth_alphatest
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

    /* Combined fog + alpha test. Fourteen variants: 7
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

    /* Smooth fog. Nine variants: untextured, textured, and
     * textured with each of the seven alpha compare functions. The untextured
     * smooth alphatest variants are a group of their own, after the smooth
     * points below. */
    V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG,

    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_GREATER,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_LESS,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_EQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_LEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_NOTEQUAL,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_NEVER,

    /* Multitexture fog: GL_MODULATE, GL_DECAL and GL_REPLACE. */
    V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_FOG,
    V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_DECAL_FOG,
    V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_REPLACE_FOG,

    /* THE TWO LIT VERTEX SHADERS, code slots 64 and 65. They are VERTEX
     * shaders declared among the fragment ones, which is placement and nothing
     * more: a code slot is type-agnostic, because draw.c holds the fragment
     * and vertex code addresses as two independent fields, so a fragment
     * slot hosts a vertex shader perfectly well. See the derivation
     * comment on the arrays themselves in v3d_assembler.c. */
    V3D_SHADER_VARIANT_VERTEX_LIT,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED,

    /* Smooth points: GL_POINT_SMOOTH for the four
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
     * reading w from the VPM and shifting every later input index by one. */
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
     * The other modes need no shader here: GL_MODULATE is the combine these
     * hosts already compute, REPLACE (and DECAL on a texture without alpha)
     * is done by feeding the modulate a primary colour (draw.c,
     * replace_white): white, (1,1,1,Af) for a texture without alpha, or
     * (Cf,1) for an ALPHA texture under REPLACE. DECAL on a texture with
     * alpha has the ENVDECAL pair below. */
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD_ENVADD,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD_ENVBLEND,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD,
    V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVBLEND,

    /* The byte-order-swapping vertex/coordinate pair: the same two base
     * shaders, each reversing its VPM inputs so a record can point at
     * 68k-native vertex data with no CPU swap. */
    V3D_SHADER_VARIANT_VERTEX_BESWAP,
    V3D_SHADER_VARIANT_COORDINATE_BESWAP,

    /* GL_ADD on texture unit 1 (EXT_texture_env_add), without and with fog. */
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
     * smooth and smooth textured. Their coordinate shader is
     * COORDINATE_SKIN, above. */
    V3D_SHADER_VARIANT_VERTEX_SMOOTH_SKIN,
    V3D_SHADER_VARIANT_VERTEX_SMOOTH_TEXTURED_SKIN,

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

    /* GL_COLOR_MATERIAL on the multi-light tiers: the untextured, textured,
     * real-w and two-unit shapes' spot and local-viewer shaders with each
     * light's K1 half after its block (v3d_assemble_multilight_pre, cm), in
     * this order. v3d_assemble_all assembles them from a table. */
    V3D_SHADER_VARIANT_VERTEX_LIT_COLORMATERIAL_SPOT_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_COLORMATERIAL_SPOT_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_COLORMATERIAL_SPOT_N8,
    V3D_SHADER_VARIANT_VERTEX_LIT_COLORMATERIAL_LOCAL_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_COLORMATERIAL_LOCAL_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_COLORMATERIAL_LOCAL_N8,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_COLORMATERIAL_SPOT_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_COLORMATERIAL_SPOT_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_COLORMATERIAL_SPOT_N8,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_COLORMATERIAL_LOCAL_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_COLORMATERIAL_LOCAL_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_COLORMATERIAL_LOCAL_N8,
    V3D_SHADER_VARIANT_VERTEX_LIT_REALW_COLORMATERIAL_SPOT_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_REALW_COLORMATERIAL_SPOT_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_REALW_COLORMATERIAL_SPOT_N8,
    V3D_SHADER_VARIANT_VERTEX_LIT_REALW_COLORMATERIAL_LOCAL_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_REALW_COLORMATERIAL_LOCAL_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_REALW_COLORMATERIAL_LOCAL_N8,
    V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_COLORMATERIAL_SPOT_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_COLORMATERIAL_SPOT_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_COLORMATERIAL_SPOT_N8,
    V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_COLORMATERIAL_LOCAL_N2,
    V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_COLORMATERIAL_LOCAL_N4,
    V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_COLORMATERIAL_LOCAL_N8,

    /* Counts the entries above; sizes v3d_shader_variants[]. */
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
 * Assembles the built-in shaders via the QPU assembler, into a pool
 * allocated here, and points v3d_shader_variants[] at them. Returns TRUE on
 * success, FALSE if the buffers cannot be allocated or any shader fails to
 * assemble/pack/validate (nothing is reported); on FALSE nothing stays
 * allocated.
 * After a TRUE, the caller frees the pool with v3d_free_builtin_shaders once it
 * has copied the code where it needs it (gl_EnsureShaders: to the GPU).
 */
int v3d_assemble_builtin_shaders(V3DDevice* device);
void v3d_free_builtin_shaders(V3DDevice* device);

/*
 * RUN-TIME GENERATED SHADERS: the extended texture path (drawext.c).
 *
 * A draw the variants above cannot express -- a texture unit above 1,
 * GL_COMBINE (GL_ARB_texture_env_combine, _dot3, _crossbar), a cube map or
 * other unit state the variants lack, a user clip plane, the logic op, the
 * polygon stipple, or a vertex-blended draw -- gets a vertex and fragment
 * shader written for its state: per enabled unit one TMU lookup and its
 * combine arithmetic, then the fog, alpha-test and TLB pieces the
 * hand-written fragment shaders use. The text goes through the
 * same assembler and validator as the built-in shaders. drawext.c caches the
 * code per context, keyed on V3DGenKey, so a key is assembled once.
 *
 * EVERY UNIT IS A COMBINER. drawext.c turns GL_MODULATE, GL_REPLACE, GL_DECAL,
 * GL_BLEND and GL_ADD into the combine functions and sources that give GL
 * 1.3's table 3.22 for the texture's base format, so the generator knows one
 * kind of unit. A unit that is off (disabled, or no complete texture) has
 * env OFF and every other field zero: no lookup, no varying, no arithmetic.
 *
 * THE KEY IS COMPARED AS BYTES, so drawext.c zeroes it first and leaves every
 * field a unit does not use at zero (the arguments past the function's count,
 * the alpha half of a DOT3_RGBA unit).
 */
#define V3D_GEN_UNITS 4

enum { V3D_GEN_ENV_OFF = 0, V3D_GEN_ENV_COMBINE };
/* The texture target: 2D (two coordinates, TMUT then TMUS), or the cube map
 * (three -- s, t, r, a direction the TMU picks the face from -- TMUT, TMUR,
 * then TMUSCM, the cube map's trigger). The
 * lookup and the coordinate varyings are the only code that differs: three
 * varyings a cube unit, two a 2D one, in unit order; a cube lookup's three TMU
 * writes count against the FIFO (see the batches). A 3D texture takes s, t, r
 * as a cube map does, triggered by TMUS. */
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
    v3d_u8 gen;          /* SKIN only: coordinates generated on the GPU, V3D_GEN_TG_GEN */
} V3DGenUnit;

/* A skinned draw's eye-space texgen, from the blended eye position and
 * normal: per coordinate EYE_LINEAR, SPHERE_MAP (s and t), REFLECTION_MAP or
 * NORMAL_MAP. V3DGenUnit.gen holds s in bits 0-2, t in bits 3-5, r in bits
 * 6-7 as 0 none, 1 EYE, 2 REFL, 3 NORMAL (GL has no sphere map for r); the
 * unit's texture matrix then applies on the GPU. V3DGenKey.tg: the normal
 * normalised first (GL_NORMALIZE or GL_RESCALE_NORMAL). */
enum { V3D_GEN_TG_NONE = 0, V3D_GEN_TG_EYE, V3D_GEN_TG_SPHERE, V3D_GEN_TG_REFL, V3D_GEN_TG_NORMAL };
#define V3D_GEN_TG_GEN(s, t, r) ((s) | ((t) << 3) | (((r) == V3D_GEN_TG_EYE) ? 0x40 : \
                                 ((r) == V3D_GEN_TG_REFL) ? 0x80 : ((r) == V3D_GEN_TG_NORMAL) ? 0xC0 : 0))
#define V3D_GEN_TG_NORMALIZE 0x01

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
    v3d_u8 tg;           /* SKIN with a unit's gen: V3D_GEN_TG_NORMALIZE */
    v3d_u8 pad[2];
} V3DGenKey;

/* The built-in shapes a key can take on (flags), each the variant path's own:
 * COLMAT  GL_COLOR_MATERIAL, the colour read after the normal: lit 1 the
 *         45-word tail; lit 2, 4, 8 each light's K1 half after its block;
 * SPOT    lit 2, 4, 8 without local: the spot twins' tail and light blocks;
 * SEPSPEC lit 1, unit 0 in GL_MODULATE alone: the secondary colour, added
 *         after the texture;
 * POINT   GL_POINT_SMOOTH, unit 0 at most: the disc, from the implicit point
 *         coordinate, its size a fragment uniform;
 * SKIN    a blended draw: the skinned vertex shader, any units, its 47 words
 *         then the planes in eye space; lit (with COLMAT, SPOT, SEPSPEC as
 *         above), with a unit's gen or with real_w, a skinned prologue that
 *         blends the normal too and generates the coordinates, then the lit
 *         shader after its loads or the skinned shader's projection; real_w
 *         blends (x,y,z,w) in it and in the coordinate shader;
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
 * it: fu[] lists, in read order, what each word is. drawext.c writes the words
 * in that order. The vertex stream is the built-in shaders': the clip planes,
 * v3d_my_uniforms, then for a lit draw the tail of its tier (45 words with
 * colour material, 26 + 20 a light for the spot and local-viewer blocks); a
 * skinned one is the skinned shaders' 47 words, then the planes, then lit
 * the tail, its modelview and normal matrix the identity. With a unit's gen,
 * its words (each EYE coordinate's plane, then the texture matrix: rows s,t
 * of 3 for a 2D unit, s,t,r of 4 for three coordinates) come after the 12
 * TMU configs, before the projection, and the coordinate shader takes a
 * copy of the 47 words without them.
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
    int    coord_count;    /* instructions, after the vertex shader: the coordinate
                            * shader for the position record -- a built-in one (real w
                            * or not, skinned for SKIN) or, for SKIN with real_w, a
                            * generated one -- so a program needs nothing from the
                            * shader pool */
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
 * assembler or validator refuses (not reported), which the same key will
 * meet again; -1 when its working memory could not be had, which may pass --
 * the caller may try the key again later. Uses the assembler's statics: the
 * caller holds the shader lock (mglv3d_ShaderSem, draw.c).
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
 * What it buys: each failure is recorded by name, so a test build names it
 * whether or not D() is compiled in. And with v3d_assemble_report_all set,
 * assembly carries on past a failure and records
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
 * (a demo header),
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
