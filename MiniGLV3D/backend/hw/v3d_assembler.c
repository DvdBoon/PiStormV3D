/*
 * (C) 2025-2026 Dennis van der Boon
 */

/*
 * QPU shader assembler, ported from the author's earlier rpiv3d.library
 * (a single-header library -- #define V3D_ASSEMBLER_IMPLEMENTATION then
 * #include to get the implementation, matching stb-style headers).
 * v3d_assembler.h holds that header; this file is the adaptation layer
 * rpiv3d.library's own top matter provided, rewritten for MiniGLV3D.
 *
 * v3d_assembler.h needs two REQUIRED macros defined before inclusion:
 *  - v3d_memcmp: standard memcmp, no adaptation needed.
 *  - v3d_vsnprintf: only called by the header's disassembler section
 *    ("// >>> qpu_disasm.c", a single call site inside `append()`) --
 *    MiniGLV3D only ever ASSEMBLES (mnemonics -> machine code), never
 *    disassembles, so that code path is dead for our purposes. Stubbed
 *    rather than porting rpiv3d.library's own myvsnprintf (which used a
 *    global library-base pointer -- exactly the kind of global-state pattern
 *    MiniGLV3D's architecture avoids; V3DDevice is always passed
 *    explicitly, never assumed via a global).
 *
 * struct v3d_device_info: v3d_assembler.h only forward-declares this
 * (`struct v3d_device_info;`) and uses it via pointer (devinfo->ver
 * etc.) -- needs the FULL definition in scope before the implementation
 * block. v3d_device.h's struct v3d_device_info is field-identical to
 * rpiv3d.library's original, so including it first is sufficient --
 * no new struct needed.
 *
 * D macro collision: v3d_assembler.h defines its own `#define D 1 //
 * Destination` internally (a QPU opcode-encoding field constant,
 * unrelated to this codebase's D()/E() debug-print macros) -- colliding
 * with v3d_debug.h's D(x). rpiv3d.library's own assembler handles this by
 * NOT including v3d_debug.h until AFTER the implementation block (letting
 * v3d_assembler.h's own D win during that section, since it also
 * self-declares kprintf/E() -- see its own line ~90), then `#undef D` +
 * `#include "v3d_debug.h"` afterward to restore normal D()/E() for the
 * rest of this file. Same pattern here.
 */

#include <exec/execbase.h>
#include <string.h>
#include <stdarg.h>

#include "../include/v3d_device.h"

#define v3d_memcmp memcmp

/* Parameters intentionally unnamed -- never dereferenced, this is a
 * stub (see the file-level comment on v3d_vsnprintf above). Avoids
 * vbcc's "statement has no effect" warning on (void)-cast idioms for
 * silencing unused-parameter warnings, since there's no parameter name
 * to warn about in the first place. */
static size_t v3d_assembler_vsnprintf_stub(char* s, size_t n, const char* format, va_list args)
{
    /* unused params, intentionally not referenced -- see file-level comment above */
    return 0;
}
#define v3d_vsnprintf v3d_assembler_vsnprintf_stub

#define V3D_ASSEMBLER_IMPLEMENTATION
#include "v3d_assembler.h"
#undef V3D_ASSEMBLER_IMPLEMENTATION

#undef D
#include "v3d_debug.h"

/*
 * Shader mnemonic source, copied verbatim from rpiv3d.library's active set:
 * its pseudocode+mnemonic form, without the register-allocation comments.
 */
/*
 * The RENDER-pass vertex shader must produce the FINAL, viewport-scaled
 * device-space Z itself: this shader's "z_sc" output (`fmul rf13, rf6,
 * r4`, i.e. z_s/w_s -- the perspective-divided clip-space Z) is scaled
 * and offset in the shader, a few instructions further down. The
 * CLIPPER_Z_SCALE_AND_OFFSET CL packet (`ClipperZScaleAndOffset(backend,
 * 0.5f, 0.5f)`, draw.c) is NOT a blanket post-shader transform applied to
 * whatever the vertex shader writes -- cross-checked against MESA's V3D
 * compiler (`broadcom/compiler/v3d_nir_lower_io.c`'s
 * `v3d_nir_lower_io_instr`, the "zs" output for the render-pass vertex
 * shader, `!is_coord`): `z = pos[2] * viewport_z_scale * rcp_wc +
 * viewport_z_offset`. An unscaled Z can fall outside the valid [0,1]
 * clip-plane range (`ClipperZMinMaxClippingPlanes(0.0, 1.0)`), and the
 * hardware's near-plane clipper then re-clips the primitive against an
 * out-of-range Z reference frame.
 *
 * Every other RENDER-pass vertex shader below does the same (they all copy
 * this matrix-multiply-and-z_sc core verbatim) -- NOT the coordinate
 * shaders, which per MESA's
 * own convention (`is_coord` outputs the RAW 4-component clip position
 * for the BINNING pass, never a scaled "zs") keeps writing unscaled Z.
 */
static const char* g_vertex_shader_assembly[] =
{
	// set the model w value w_m = 1.0
	//mov_addalu( assembler, w_m, immfp2(0) );

    "or rf3, 0x3f800000, 0x3f800000 ; nop",

	// get the scale factor to use with xP and yP
	//ldunifrf( assembler, scale_p );

    "nop ; nop ; ldunifrf.rf10",

    /* Separate Y-axis screen-space scale (rf14, free/untouched here): a
     * non-square screen needs its own Y scale rather than sharing scale_p
     * with X. Second
     * uniform in stream order right after scale_p (rf10), before the
     * M_00.. matrix uniforms -- draw.c's v3d_my_uniforms struct has a
     * matching scale_p_y field at this exact position. */
    "nop ; nop ; ldunifrf.rf14", // scale_p_y

	// retrieve x_m, y_m, z_m model coordinates
	// from the three VPM offsets
	///ldvpmv_in( assembler, x_m, immi(0) );
	///ldvpmv_in( assembler, y_m, immi(1) );
	///ldvpmv_in( assembler, z_m, immi(2) );

    "ldvpmv_in rf0,  0 ; nop",
    "ldvpmv_in rf1,  1 ; nop",
    "ldvpmv_in rf2,  2 ; nop",

	// retrieve (s,t) texture coordinate for the vertex
	// from the VPM
	//ldvpmv_in( assembler, s, immi(3) );
	//ldvpmv_in( assembler, t, immi(4) );

    "ldvpmv_in rf11,  3 ; nop",
    "ldvpmv_in rf12,  4 ; nop",

	// calculate x_s y_s z_s w_s
	// from x_m y_m z_m w_m using M_ms
	// this does the matrix multiply
	// it reads the matrix coefficients from the uniforms
	// r0 and r5 are overwritten as a side effect

    //
    //DO MATRIX MAGIC!!
    //

    //	  qpu_mul_v4_m44(
	//	  assembler,
	//	  x_m, y_m, z_m, w_m,   -> rf0, rf1, rf2, rf3
	//	  x_s, y_s, z_s, w_s    -> rf4, rf5, rf6, rf7

    // x_out = x_in M_00 + y_in M_10 + z_in M_20 + w_in M_30
	// r5 = M_00
	//ldunif( assembler );

    "nop ; nop ; ldunif",

	// x_out = x_in M_00
	//fmul( assembler, x_out, x_in, r(5) );
    // r5 = M_10
	//ldunif( assembler );

    "nop ; fmul rf4, rf0, r5 ; ldunif",

	// acc = y_m M_10
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// x_out += y_in M_10
	// x_out  = x_in M_00 + y_in M_10
	//fadd( assembler, x_out, x_out, acc );
	// r5 = M_20
	//ldunif( assembler );

    "fadd rf4, rf4, r0 ; nop ; ldunif",

	// acc = z_in M_20
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// x_out += z_in M_20
	// x_out  = x_in M_00 + y_in M_10 + z_in M_20
	//fadd( assembler, x_out, x_out, acc );
	// r5 = M_30
	//ldunif( assembler );

    "fadd rf4, rf4, r0 ; nop ; ldunif",

	// acc = w_in M_30
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// x_out += w_in M_30
	// x_out  = x_in M_00 + y_in M_10 + z_in M_20 + w_in M_30
	//fadd( assembler, x_out, x_out, acc );
	// r5 = M_01
	//ldunif( assembler );

    "fadd rf4, rf4, r0 ; nop ; ldunif",

	// y_out = x_in M_01
	//fmul( assembler, y_out, x_in, r(5) );
	// r5 = M_11
	//ldunif( assembler );

    "nop ; fmul rf5, rf0, r5 ; ldunif",

	// acc = y_in M_11
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// y_out += y_in M_11
	// y_out  = x_in M_01 + y_in M_11
	//fadd( assembler, y_out, y_out, acc );
	// r5 = M_21
	//ldunif( assembler );

    "fadd rf5, rf5, r0 ; nop ; ldunif",

	// acc = z_in M_21
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// y_out += z_in M_21
	// y_out  = x_in M_01 + y_in M_11 + z_in M_21
	//fadd( assembler, y_out, y_out, acc );
	// r5 = M_31
	//ldunif( assembler );

    "fadd rf5, rf5, r0 ; nop ; ldunif",

	// acc = w_in M_31
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// y_out += w_in M_31
	// y_out  = x_in M_01 + y_in M_11 + z_in M_21 + w_in M_31
	//fadd( assembler, y_out, y_out, acc );
	// r5 = M_02
	//ldunif( assembler );

    "fadd rf5, rf5, r0 ; nop ; ldunif",

	// z_out = x_in M_02
	//fmul( assembler, z_out, x_in, r(5) );
	// r5 = M_12
	//ldunif( assembler );

    "nop ; fmul rf6, rf0, r5 ; ldunif",

	// acc = y_in M_12
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// z_out += y_in M_12
	// z_out  = z_in M_02 + y_in M_12
	//fadd( assembler, z_out, z_out, acc );
	// r5 = M_22
	//ldunif( assembler );

    "fadd rf6, rf6, r0 ; nop ; ldunif",

	// acc = z_in M_22
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// z_out += z_in M_22
	// z_out  = z_in M_02 + y_in M_12 + z_in M_22
	//fadd( assembler, z_out, z_out, acc );
	// r5 = M_32
	//ldunif( assembler );

    "fadd rf6, rf6, r0 ; nop ; ldunif",

	// acc = w_in M_32
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// z_out += w_in M_32
	// z_out  = z_in M_02 + y_in M_12 + z_in M_22 + w_in M_32
	//fadd( assembler, z_out, z_out, acc );
	// r5 = M_03
	//ldunif( assembler );

    "fadd rf6, rf6, r0 ; nop ; ldunif",

	// w_s = x_in M_03
	//fmul( assembler, w_out, x_in, r(5) );
	// r5 = M_13
	//ldunif( assembler );

    "nop ; fmul rf7, rf0, r5 ; ldunif",

	// acc = y_in M_13
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// w_out += y_in M_13
	// w_out  = x_in M_03 + y_in M_13
	//fadd( assembler, w_out, w_out, acc );
	// r5 = M_23
	//ldunif( assembler );

    "fadd rf7, rf7, r0 ; nop ; ldunif",

	// acc = z_in M_23
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// w_out += z_in M_23
	// w_out  = x_in M_03 + y_in M_13 + z_in M_23
	//fadd( assembler, w_out, w_out, acc );
	// r5 = M_33
	//ldunif( assembler );

    "fadd rf7, rf7, r0 ; nop ; ldunif",

	// acc = w_in M_33
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// w_out += w_in M_33
	// w_out  = x_in M_03 + y_in M_13 + z_in M_23 + w_in M_33
	//fadd( assembler, w_out, w_out, acc );

    "fadd recip, rf7, r0 ; nop",

    //
    //END OF MATRIX
    //

	// at this point x_s, y_s, z_s, w_s are all calculated
	// now generate the x_p and y_p pixel positions

	// calculate r4 = 1 / w_s
	//mov_addalu( assembler, rmagic(recip), w_s );


	// wait an instruction for the SFU to calculate and put result into r4

    "nop ; nop",

	// x_p = x_s / w_s * 0.5 * scale_p
	// acc_a = x_s / w_s
	//fmul( assembler, acc_a, x_s, r(4) );

    "nop ; fmul r0, rf4, r4",

    // acc_a = x_s / w_s * scale_p
	//fmul( assembler, acc_a, acc_a, scale_p );

    "nop ; fmul r0, r0, rf10",

	// x_p = x_s / w_s * scale_p * 0.5 * 256.0
	//fmul( assembler, x_p, acc_a, immfp2(-1 + 8) );

    "nop ; fmul rf8, r0, 0x43000000",

	// invert sign of y_s
	// acc_a = 0.0
	//fsub( assembler, acc_a, acc_a, acc_a );

    "fsub r0, r0, r0 ; nop",

	// acc_a = 0.0 - y_s
	//fsub( assembler, acc_a, acc_a, y_s );

    "fsub r0, r0, rf5 ; nop",

	// y_p = -y_s / w_s * scale_p * 0.5 * 256.0
	// acc_a = 1 / w_s (r4) * -y_s
	//fmul( assembler, acc_a, acc_a, r(4) );

    "nop ; fmul r0, r0, r4",

	// acc_a = -y_s / w_s * scale_p_y (separate Y scale, rf14)
	//fmul( assembler, acc_a, acc_a, scale_p_y );

    "nop ; fmul r0, r0, rf14",

	// y_p = -y_s / w_s * scale_p_y * 0.5 * 256.0
	//fmul( assembler, y_p, acc_a, immfp2(-1 + 8) );

    "nop ; fmul rf9, r0, 0x43000000",

	// convert screen values to integer
	//ftoin( assembler, x_p, x_p );
	//ftoin( assembler, y_p, y_p );

    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",

	// calculate zS in Cartesian, which normalizes it
	//fmul( assembler, z_sc, z_s, r(4) );

    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values -- so these two reads must stay the LAST ldunif* in this
     * shader. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf0",          // viewport z scale  (context->sz)
    "nop ; fmul rf13, rf13, rf0 ; ldunifrf.rf1",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf1 ; nop",

	// now store everything to the VPM
	//stvpmv( assembler, immi(0), x_p );
	//stvpmv( assembler, immi(1), y_p );
	//stvpmv( assembler, immi(2), z_sc );
	// 1 / w_s
	//stvpmv( assembler, immi(3), r(4) );
	//stvpmv( assembler, immi(4), s );
	//stvpmv( assembler, immi(5), t );

    "stvpmv 0, rf8                  ; nop",
    "stvpmv 1, rf9                  ; nop",
    "stvpmv 2, rf13                 ; nop",
    "stvpmv 3, r4                   ; nop",
    "stvpmv 4, rf11                 ; nop",
    "stvpmv 5, rf12                 ; nop",

    // this is at the end of Macoy's shader but it doesn't validate
    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

static const char* g_coordinate_shader_assembly[] = {
	// set the model w value w_m = 1.0
	//mov_addalu( assembler, w_m, immfp2(0) );

    "or rf3, 0x3f800000, 0x3f800000 ; nop",

    // get the scale factor to use with xP and yP
    //ldunifrf( assembler, scale_p );

    "nop ; nop ; ldunifrf.rf10",

    /* Separate Y-axis screen-space scale -- same as
     * g_vertex_shader_assembly, see that shader's own comment. */
    "nop ; nop ; ldunifrf.rf14", // scale_p_y

	// retrieve x_m, y_m, z_m model coordinates
	// from the three VPM offsets
	//ldvpmv_in( assembler, x_m, immi(0) );
	//ldvpmv_in( assembler, y_m, immi(1) );
	//ldvpmv_in( assembler, z_m, immi(2) );

    "ldvpmv_in rf0,  0 ; nop",
    "ldvpmv_in rf1,  1 ; nop",
    "ldvpmv_in rf2,  2 ; nop",

    // calculate x_s y_s z_s w_s
	// from x_m y_m z_m w_m using M_ms
	// this does the matrix multiply
	// it reads the matrix coefficients from the uniforms
	// r0 and r5 are overwritten as a side effect
    //
    //DO MATRIX MAGIC!!
    //

    //	  qpu_mul_v4_m44(
	//	  assembler,
	//	  x_m, y_m, z_m, w_m,   -> rf0, rf1, rf2, rf3
	//	  x_s, y_s, z_s, w_s    -> rf4, rf5, rf6, rf7

    // x_out = x_in M_00 + y_in M_10 + z_in M_20 + w_in M_30
	// r5 = M_00
	//ldunif( assembler );

    "nop ; nop ; ldunif",

	// x_out = x_in M_00
	//fmul( assembler, x_out, x_in, r(5) );
    // r5 = M_10
	//ldunif( assembler );

    "nop ; fmul rf4, rf0, r5 ; ldunif",

	// acc = y_m M_10
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// x_out += y_in M_10
	// x_out  = x_in M_00 + y_in M_10
	//fadd( assembler, x_out, x_out, acc );
	// r5 = M_20
	//ldunif( assembler );

    "fadd rf4, rf4, r0 ; nop ; ldunif",

	// acc = z_in M_20
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// x_out += z_in M_20
	// x_out  = x_in M_00 + y_in M_10 + z_in M_20
	//fadd( assembler, x_out, x_out, acc );
	// r5 = M_30
	//ldunif( assembler );

    "fadd rf4, rf4, r0 ; nop ; ldunif",

	// acc = w_in M_30
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// x_out += w_in M_30
	// x_out  = x_in M_00 + y_in M_10 + z_in M_20 + w_in M_30
	//fadd( assembler, x_out, x_out, acc );
	// r5 = M_01
	//ldunif( assembler );

    "fadd rf4, rf4, r0 ; nop ; ldunif",

	// y_out = x_in M_01
	//fmul( assembler, y_out, x_in, r(5) );
	// r5 = M_11
	//ldunif( assembler );

    "nop ; fmul rf5, rf0, r5 ; ldunif",

	// acc = y_in M_11
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// y_out += y_in M_11
	// y_out  = x_in M_01 + y_in M_11
	//fadd( assembler, y_out, y_out, acc );
	// r5 = M_21
	//ldunif( assembler );

    "fadd rf5, rf5, r0 ; nop ; ldunif",

	// acc = z_in M_21
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// y_out += z_in M_21
	// y_out  = x_in M_01 + y_in M_11 + z_in M_21
	//fadd( assembler, y_out, y_out, acc );
	// r5 = M_31
	//ldunif( assembler );

    "fadd rf5, rf5, r0 ; nop ; ldunif",

	// acc = w_in M_31
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// y_out += w_in M_31
	// y_out  = x_in M_01 + y_in M_11 + z_in M_21 + w_in M_31
	//fadd( assembler, y_out, y_out, acc );
	// r5 = M_02
	//ldunif( assembler );

    "fadd rf5, rf5, r0 ; nop ; ldunif",

	// z_out = x_in M_02
	//fmul( assembler, z_out, x_in, r(5) );
	// r5 = M_12
	//ldunif( assembler );

    "nop ; fmul rf6, rf0, r5 ; ldunif",

	// acc = y_in M_12
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// z_out += y_in M_12
	// z_out  = z_in M_02 + y_in M_12
	//fadd( assembler, z_out, z_out, acc );
	// r5 = M_22
	//ldunif( assembler );

    "fadd rf6, rf6, r0 ; nop ; ldunif",

	// acc = z_in M_22
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// z_out += z_in M_22
	// z_out  = z_in M_02 + y_in M_12 + z_in M_22
	//fadd( assembler, z_out, z_out, acc );
	// r5 = M_32
	//ldunif( assembler );

    "fadd rf6, rf6, r0 ; nop ; ldunif",

	// acc = w_in M_32
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// z_out += w_in M_32
	// z_out  = z_in M_02 + y_in M_12 + z_in M_22 + w_in M_32
	//fadd( assembler, z_out, z_out, acc );
	// r5 = M_03
	//ldunif( assembler );

    "fadd rf6, rf6, r0 ; nop ; ldunif",

	// w_s = x_in M_03
	//fmul( assembler, w_out, x_in, r(5) );
	// r5 = M_13
	//ldunif( assembler );

    "nop ; fmul rf7, rf0, r5 ; ldunif",

	// acc = y_in M_13
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// w_out += y_in M_13
	// w_out  = x_in M_03 + y_in M_13
	//fadd( assembler, w_out, w_out, acc );
	// r5 = M_23
	//ldunif( assembler );

    "fadd rf7, rf7, r0 ; nop ; ldunif",

	// acc = z_in M_23
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// w_out += z_in M_23
	// w_out  = x_in M_03 + y_in M_13 + z_in M_23
	//fadd( assembler, w_out, w_out, acc );
	// r5 = M_33
	//ldunif( assembler );

    "fadd rf7, rf7, r0 ; nop ; ldunif",

	// acc = w_in M_33
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// w_out += w_in M_33
	// w_out  = x_in M_03 + y_in M_13 + z_in M_23 + w_in M_33
	//fadd( assembler, w_out, w_out, acc );

    "fadd rf7, rf7, r0 ; nop",

    //
    //END OF MATRIX
    //

    // calculate r4 = 1 / w_s - recip stores in r4
    //mov_addalu( assembler, rmagic(recip), w_s );

    "or recip, rf7, rf7             ; nop",

    // wait an instruction for the SFU to calculate and put result into r4

    "nop ; nop",

	// x_p = x_s / w_s * 0.5 * scale_p
	// acc_a = x_s / w_s
    //fmul( assembler, acc_a, x_s, r(4) );

    "nop ; fmul r0, rf4, r4",

    // acc_a = x_s / w_s * scale_p
	//fmul( assembler, acc_a, acc_a, scale_p );

    "nop ; fmul r0, r0, rf10",

    // x_p = x_s / w_s * scale_p * 0.5 * 256.0
	//fmul( assembler, x_p, acc_a, immfp2(-1 + 8) );

    "nop ; fmul rf8, r0, 0x43000000",

    // y_p = -y_s / w_s * scale_p * 0.5 * 256.0
	// acc_a = 0.0
    //fsub( assembler, acc_a, acc_a, acc_a );

    "fsub r0, r0, r0 ; nop",

	// acc_a = 0 - y_s =
	//fsub( assembler, acc_a, acc_a, y_s );

    "fsub r0, r0, rf5 ; nop",

	// acc_a = 1 / w_s (r4) * y_s
	//fmul( assembler, acc_a, acc_a, r(4) );

    "nop ; fmul r0, r0, r4",

	// acc_a = y_s / w_s * scale_p_y (separate Y scale, rf14)
	//fmul( assembler, acc_a, acc_a, scale_p_y );

    "nop ; fmul r0, r0, rf14",

	// y_p = y_s / w_s * scale_p_y * 0.5 * 256.0
	//fmul( assembler, y_p, acc_a, immfp2(-1 + 8) );

    "nop ; fmul rf9, r0, 0x43000000",

    // convert screen values to integer
	//ftoin( assembler, x_p, x_p );
	//ftoin( assembler, y_p, y_p );

    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; nop",

    // now write everything out to the vpm
	//stvpmv( assembler, immi(0), x_s );
	//stvpmv( assembler, immi(1), y_s );
	//stvpmv( assembler, immi(2), z_s );
	//stvpmv( assembler, immi(3), w_s );
	//stvpmv( assembler, immi(4), x_p );
	//stvpmv( assembler, immi(5), y_p );

    "stvpmv 0, rf4                  ; nop",
    "stvpmv 1, rf5                  ; nop",
    "stvpmv 2, rf6                  ; nop",
    "stvpmv 3, rf7                  ; nop",
    "stvpmv 4, rf8                  ; nop",
    "stvpmv 5, rf9                  ; nop",

    // this is at the end of Macoy's shader but it doesn't validate
    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/*
 * BYTE-ORDER-SWAPPING PAIR. A copy of g_vertex_shader_assembly and
 * g_coordinate_shader_assembly -- a copy rather than an in-place edit, as
 * every other variant in this file is -- whose only difference is that each
 * VPM input is byte-reversed before it is used. They let an attribute record
 * point at 68k-native (big-endian) vertex data directly, instead of the
 * driver byte-swapping every float into a packed buffer first
 * (draw.c's swap_float32_into, 9 floats per vertex).
 *
 * Selected by draw.c when g_mglv3d_beswap is set; nothing reaches them
 * otherwise.
 */
static const char* g_vertex_shader_beswap_assembly[] =
{
	// set the model w value w_m = 1.0
	//mov_addalu( assembler, w_m, immfp2(0) );

    "or rf3, 0x3f800000, 0x3f800000 ; nop",

	// get the scale factor to use with xP and yP
	//ldunifrf( assembler, scale_p );

    "nop ; nop ; ldunifrf.rf10",

    /* Separate Y-axis screen-space scale (rf14, free/untouched here): a
     * non-square screen needs its own Y scale rather than sharing scale_p
     * with X. Second
     * uniform in stream order right after scale_p (rf10), before the
     * M_00.. matrix uniforms -- draw.c's v3d_my_uniforms struct has a
     * matching scale_p_y field at this exact position. */
    "nop ; nop ; ldunifrf.rf14", // scale_p_y

	// retrieve x_m, y_m, z_m model coordinates
	// from the three VPM offsets
	///ldvpmv_in( assembler, x_m, immi(0) );
	///ldvpmv_in( assembler, y_m, immi(1) );
	///ldvpmv_in( assembler, z_m, immi(2) );

    "ldvpmv_in rf0,  0 ; nop",
    "ldvpmv_in rf1,  1 ; nop",
    "ldvpmv_in rf2,  2 ; nop",

	// retrieve (s,t) texture coordinate for the vertex
	// from the VPM
	//ldvpmv_in( assembler, s, immi(3) );
	//ldvpmv_in( assembler, t, immi(4) );

    "ldvpmv_in rf11,  3 ; nop",
    "ldvpmv_in rf12,  4 ; nop",

    /* BYTE-ORDER SWAP OF THE VPM INPUTS. The values above arrived as raw
     * 32-bit words -- an INT record with read_as_int_uint set, pointed
     * straight at the application's own big-endian arrays, so no CPU swap and
     * no packed copy happened on the way in. Each is reversed in place here
     * and the rest of the shader is untouched.
     *
     * rf4/rf5 hold the two masks. They are the matrix multiply's own x_s/y_s
     * outputs, written a few instructions below and dead until then, so the
     * swap costs no register of its own -- which is what lets the same block
     * fit the shaders that already reach rf31.
     *
     * The masks are built from small immediates rather than read as uniforms:
     * 0xFF00FF00 is not a small immediate, 15 is, and the uniform stream's
     * order is load-bearing (draw.c's v3d_my_uniforms). Shift and rotate use
     * only the low 5 bits of their operand, so `-16` shifts by 16 and `-8`
     * rotates right by 24. */
    "or rf4, 15, 15 ; nop",       // rf4 = 0x0000000F
    "shl rf5, rf4, 4 ; nop",      // rf5 = 0x000000F0
    "or rf4, rf4, rf5 ; nop",     // rf4 = 0x000000FF
    "shl rf5, rf4, -16 ; nop",    // rf5 = 0x00FF0000
    "or rf4, rf4, rf5 ; nop",     // rf4 = 0x00FF00FF
    "not rf5, rf4 ; nop",         // rf5 = 0xFF00FF00

    /* x_m */
    "ror r0, rf0, 8 ; nop",
    "ror r1, rf0, -8 ; nop",
    "and r0, r0, rf5 ; nop",
    "and r1, r1, rf4 ; nop",
    "or rf0, r0, r1 ; nop",

    /* y_m */
    "ror r0, rf1, 8 ; nop",
    "ror r1, rf1, -8 ; nop",
    "and r0, r0, rf5 ; nop",
    "and r1, r1, rf4 ; nop",
    "or rf1, r0, r1 ; nop",

    /* z_m */
    "ror r0, rf2, 8 ; nop",
    "ror r1, rf2, -8 ; nop",
    "and r0, r0, rf5 ; nop",
    "and r1, r1, rf4 ; nop",
    "or rf2, r0, r1 ; nop",

    /* s */
    "ror r0, rf11, 8 ; nop",
    "ror r1, rf11, -8 ; nop",
    "and r0, r0, rf5 ; nop",
    "and r1, r1, rf4 ; nop",
    "or rf11, r0, r1 ; nop",

    /* t */
    "ror r0, rf12, 8 ; nop",
    "ror r1, rf12, -8 ; nop",
    "and r0, r0, rf5 ; nop",
    "and r1, r1, rf4 ; nop",
    "or rf12, r0, r1 ; nop",

	// calculate x_s y_s z_s w_s
	// from x_m y_m z_m w_m using M_ms
	// this does the matrix multiply
	// it reads the matrix coefficients from the uniforms
	// r0 and r5 are overwritten as a side effect

    //
    //DO MATRIX MAGIC!!
    //

    //	  qpu_mul_v4_m44(
	//	  assembler,
	//	  x_m, y_m, z_m, w_m,   -> rf0, rf1, rf2, rf3
	//	  x_s, y_s, z_s, w_s    -> rf4, rf5, rf6, rf7

    // x_out = x_in M_00 + y_in M_10 + z_in M_20 + w_in M_30
	// r5 = M_00
	//ldunif( assembler );

    "nop ; nop ; ldunif",

	// x_out = x_in M_00
	//fmul( assembler, x_out, x_in, r(5) );
    // r5 = M_10
	//ldunif( assembler );

    "nop ; fmul rf4, rf0, r5 ; ldunif",

	// acc = y_m M_10
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// x_out += y_in M_10
	// x_out  = x_in M_00 + y_in M_10
	//fadd( assembler, x_out, x_out, acc );
	// r5 = M_20
	//ldunif( assembler );

    "fadd rf4, rf4, r0 ; nop ; ldunif",

	// acc = z_in M_20
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// x_out += z_in M_20
	// x_out  = x_in M_00 + y_in M_10 + z_in M_20
	//fadd( assembler, x_out, x_out, acc );
	// r5 = M_30
	//ldunif( assembler );

    "fadd rf4, rf4, r0 ; nop ; ldunif",

	// acc = w_in M_30
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// x_out += w_in M_30
	// x_out  = x_in M_00 + y_in M_10 + z_in M_20 + w_in M_30
	//fadd( assembler, x_out, x_out, acc );
	// r5 = M_01
	//ldunif( assembler );

    "fadd rf4, rf4, r0 ; nop ; ldunif",

	// y_out = x_in M_01
	//fmul( assembler, y_out, x_in, r(5) );
	// r5 = M_11
	//ldunif( assembler );

    "nop ; fmul rf5, rf0, r5 ; ldunif",

	// acc = y_in M_11
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// y_out += y_in M_11
	// y_out  = x_in M_01 + y_in M_11
	//fadd( assembler, y_out, y_out, acc );
	// r5 = M_21
	//ldunif( assembler );

    "fadd rf5, rf5, r0 ; nop ; ldunif",

	// acc = z_in M_21
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// y_out += z_in M_21
	// y_out  = x_in M_01 + y_in M_11 + z_in M_21
	//fadd( assembler, y_out, y_out, acc );
	// r5 = M_31
	//ldunif( assembler );

    "fadd rf5, rf5, r0 ; nop ; ldunif",

	// acc = w_in M_31
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// y_out += w_in M_31
	// y_out  = x_in M_01 + y_in M_11 + z_in M_21 + w_in M_31
	//fadd( assembler, y_out, y_out, acc );
	// r5 = M_02
	//ldunif( assembler );

    "fadd rf5, rf5, r0 ; nop ; ldunif",

	// z_out = x_in M_02
	//fmul( assembler, z_out, x_in, r(5) );
	// r5 = M_12
	//ldunif( assembler );

    "nop ; fmul rf6, rf0, r5 ; ldunif",

	// acc = y_in M_12
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// z_out += y_in M_12
	// z_out  = z_in M_02 + y_in M_12
	//fadd( assembler, z_out, z_out, acc );
	// r5 = M_22
	//ldunif( assembler );

    "fadd rf6, rf6, r0 ; nop ; ldunif",

	// acc = z_in M_22
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// z_out += z_in M_22
	// z_out  = z_in M_02 + y_in M_12 + z_in M_22
	//fadd( assembler, z_out, z_out, acc );
	// r5 = M_32
	//ldunif( assembler );

    "fadd rf6, rf6, r0 ; nop ; ldunif",

	// acc = w_in M_32
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// z_out += w_in M_32
	// z_out  = z_in M_02 + y_in M_12 + z_in M_22 + w_in M_32
	//fadd( assembler, z_out, z_out, acc );
	// r5 = M_03
	//ldunif( assembler );

    "fadd rf6, rf6, r0 ; nop ; ldunif",

	// w_s = x_in M_03
	//fmul( assembler, w_out, x_in, r(5) );
	// r5 = M_13
	//ldunif( assembler );

    "nop ; fmul rf7, rf0, r5 ; ldunif",

	// acc = y_in M_13
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// w_out += y_in M_13
	// w_out  = x_in M_03 + y_in M_13
	//fadd( assembler, w_out, w_out, acc );
	// r5 = M_23
	//ldunif( assembler );

    "fadd rf7, rf7, r0 ; nop ; ldunif",

	// acc = z_in M_23
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// w_out += z_in M_23
	// w_out  = x_in M_03 + y_in M_13 + z_in M_23
	//fadd( assembler, w_out, w_out, acc );
	// r5 = M_33
	//ldunif( assembler );

    "fadd rf7, rf7, r0 ; nop ; ldunif",

	// acc = w_in M_33
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// w_out += w_in M_33
	// w_out  = x_in M_03 + y_in M_13 + z_in M_23 + w_in M_33
	//fadd( assembler, w_out, w_out, acc );

    "fadd recip, rf7, r0 ; nop",

    //
    //END OF MATRIX
    //

	// at this point x_s, y_s, z_s, w_s are all calculated
	// now generate the x_p and y_p pixel positions

	// calculate r4 = 1 / w_s
	//mov_addalu( assembler, rmagic(recip), w_s );


	// wait an instruction for the SFU to calculate and put result into r4

    "nop ; nop",

	// x_p = x_s / w_s * 0.5 * scale_p
	// acc_a = x_s / w_s
	//fmul( assembler, acc_a, x_s, r(4) );

    "nop ; fmul r0, rf4, r4",

    // acc_a = x_s / w_s * scale_p
	//fmul( assembler, acc_a, acc_a, scale_p );

    "nop ; fmul r0, r0, rf10",

	// x_p = x_s / w_s * scale_p * 0.5 * 256.0
	//fmul( assembler, x_p, acc_a, immfp2(-1 + 8) );

    "nop ; fmul rf8, r0, 0x43000000",

	// invert sign of y_s
	// acc_a = 0.0
	//fsub( assembler, acc_a, acc_a, acc_a );

    "fsub r0, r0, r0 ; nop",

	// acc_a = 0.0 - y_s
	//fsub( assembler, acc_a, acc_a, y_s );

    "fsub r0, r0, rf5 ; nop",

	// y_p = -y_s / w_s * scale_p * 0.5 * 256.0
	// acc_a = 1 / w_s (r4) * -y_s
	//fmul( assembler, acc_a, acc_a, r(4) );

    "nop ; fmul r0, r0, r4",

	// acc_a = -y_s / w_s * scale_p_y (separate Y scale, rf14)
	//fmul( assembler, acc_a, acc_a, scale_p_y );

    "nop ; fmul r0, r0, rf14",

	// y_p = -y_s / w_s * scale_p_y * 0.5 * 256.0
	//fmul( assembler, y_p, acc_a, immfp2(-1 + 8) );

    "nop ; fmul rf9, r0, 0x43000000",

	// convert screen values to integer
	//ftoin( assembler, x_p, x_p );
	//ftoin( assembler, y_p, y_p );

    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",

	// calculate zS in Cartesian, which normalizes it
	//fmul( assembler, z_sc, z_s, r(4) );

    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values -- so these two reads must stay the LAST ldunif* in this
     * shader. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf0",          // viewport z scale  (context->sz)
    "nop ; fmul rf13, rf13, rf0 ; ldunifrf.rf1",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf1 ; nop",

	// now store everything to the VPM
	//stvpmv( assembler, immi(0), x_p );
	//stvpmv( assembler, immi(1), y_p );
	//stvpmv( assembler, immi(2), z_sc );
	// 1 / w_s
	//stvpmv( assembler, immi(3), r(4) );
	//stvpmv( assembler, immi(4), s );
	//stvpmv( assembler, immi(5), t );

    "stvpmv 0, rf8                  ; nop",
    "stvpmv 1, rf9                  ; nop",
    "stvpmv 2, rf13                 ; nop",
    "stvpmv 3, r4                   ; nop",
    "stvpmv 4, rf11                 ; nop",
    "stvpmv 5, rf12                 ; nop",

    // this is at the end of Macoy's shader but it doesn't validate
    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

static const char* g_coordinate_shader_beswap_assembly[] = {
	// set the model w value w_m = 1.0
	//mov_addalu( assembler, w_m, immfp2(0) );

    "or rf3, 0x3f800000, 0x3f800000 ; nop",

    // get the scale factor to use with xP and yP
    //ldunifrf( assembler, scale_p );

    "nop ; nop ; ldunifrf.rf10",

    /* Separate Y-axis screen-space scale -- same as
     * g_vertex_shader_assembly, see that shader's own comment. */
    "nop ; nop ; ldunifrf.rf14", // scale_p_y

	// retrieve x_m, y_m, z_m model coordinates
	// from the three VPM offsets
	//ldvpmv_in( assembler, x_m, immi(0) );
	//ldvpmv_in( assembler, y_m, immi(1) );
	//ldvpmv_in( assembler, z_m, immi(2) );

    "ldvpmv_in rf0,  0 ; nop",
    "ldvpmv_in rf1,  1 ; nop",
    "ldvpmv_in rf2,  2 ; nop",

    /* Byte-order swap of the three position inputs -- same block as
     * g_vertex_shader_beswap_assembly, see that shader's own comment. The
     * BINNING pass reads position again, so it needs the swap too or the
     * primitive is binned from garbage coordinates. */
    "or rf4, 15, 15 ; nop",       // rf4 = 0x0000000F
    "shl rf5, rf4, 4 ; nop",      // rf5 = 0x000000F0
    "or rf4, rf4, rf5 ; nop",     // rf4 = 0x000000FF
    "shl rf5, rf4, -16 ; nop",    // rf5 = 0x00FF0000
    "or rf4, rf4, rf5 ; nop",     // rf4 = 0x00FF00FF
    "not rf5, rf4 ; nop",         // rf5 = 0xFF00FF00

    /* x_m */
    "ror r0, rf0, 8 ; nop",
    "ror r1, rf0, -8 ; nop",
    "and r0, r0, rf5 ; nop",
    "and r1, r1, rf4 ; nop",
    "or rf0, r0, r1 ; nop",

    /* y_m */
    "ror r0, rf1, 8 ; nop",
    "ror r1, rf1, -8 ; nop",
    "and r0, r0, rf5 ; nop",
    "and r1, r1, rf4 ; nop",
    "or rf1, r0, r1 ; nop",

    /* z_m */
    "ror r0, rf2, 8 ; nop",
    "ror r1, rf2, -8 ; nop",
    "and r0, r0, rf5 ; nop",
    "and r1, r1, rf4 ; nop",
    "or rf2, r0, r1 ; nop",

    // calculate x_s y_s z_s w_s
	// from x_m y_m z_m w_m using M_ms
	// this does the matrix multiply
	// it reads the matrix coefficients from the uniforms
	// r0 and r5 are overwritten as a side effect
    //
    //DO MATRIX MAGIC!!
    //

    //	  qpu_mul_v4_m44(
	//	  assembler,
	//	  x_m, y_m, z_m, w_m,   -> rf0, rf1, rf2, rf3
	//	  x_s, y_s, z_s, w_s    -> rf4, rf5, rf6, rf7

    // x_out = x_in M_00 + y_in M_10 + z_in M_20 + w_in M_30
	// r5 = M_00
	//ldunif( assembler );

    "nop ; nop ; ldunif",

	// x_out = x_in M_00
	//fmul( assembler, x_out, x_in, r(5) );
    // r5 = M_10
	//ldunif( assembler );

    "nop ; fmul rf4, rf0, r5 ; ldunif",

	// acc = y_m M_10
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// x_out += y_in M_10
	// x_out  = x_in M_00 + y_in M_10
	//fadd( assembler, x_out, x_out, acc );
	// r5 = M_20
	//ldunif( assembler );

    "fadd rf4, rf4, r0 ; nop ; ldunif",

	// acc = z_in M_20
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// x_out += z_in M_20
	// x_out  = x_in M_00 + y_in M_10 + z_in M_20
	//fadd( assembler, x_out, x_out, acc );
	// r5 = M_30
	//ldunif( assembler );

    "fadd rf4, rf4, r0 ; nop ; ldunif",

	// acc = w_in M_30
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// x_out += w_in M_30
	// x_out  = x_in M_00 + y_in M_10 + z_in M_20 + w_in M_30
	//fadd( assembler, x_out, x_out, acc );
	// r5 = M_01
	//ldunif( assembler );

    "fadd rf4, rf4, r0 ; nop ; ldunif",

	// y_out = x_in M_01
	//fmul( assembler, y_out, x_in, r(5) );
	// r5 = M_11
	//ldunif( assembler );

    "nop ; fmul rf5, rf0, r5 ; ldunif",

	// acc = y_in M_11
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// y_out += y_in M_11
	// y_out  = x_in M_01 + y_in M_11
	//fadd( assembler, y_out, y_out, acc );
	// r5 = M_21
	//ldunif( assembler );

    "fadd rf5, rf5, r0 ; nop ; ldunif",

	// acc = z_in M_21
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// y_out += z_in M_21
	// y_out  = x_in M_01 + y_in M_11 + z_in M_21
	//fadd( assembler, y_out, y_out, acc );
	// r5 = M_31
	//ldunif( assembler );

    "fadd rf5, rf5, r0 ; nop ; ldunif",

	// acc = w_in M_31
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// y_out += w_in M_31
	// y_out  = x_in M_01 + y_in M_11 + z_in M_21 + w_in M_31
	//fadd( assembler, y_out, y_out, acc );
	// r5 = M_02
	//ldunif( assembler );

    "fadd rf5, rf5, r0 ; nop ; ldunif",

	// z_out = x_in M_02
	//fmul( assembler, z_out, x_in, r(5) );
	// r5 = M_12
	//ldunif( assembler );

    "nop ; fmul rf6, rf0, r5 ; ldunif",

	// acc = y_in M_12
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// z_out += y_in M_12
	// z_out  = z_in M_02 + y_in M_12
	//fadd( assembler, z_out, z_out, acc );
	// r5 = M_22
	//ldunif( assembler );

    "fadd rf6, rf6, r0 ; nop ; ldunif",

	// acc = z_in M_22
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// z_out += z_in M_22
	// z_out  = z_in M_02 + y_in M_12 + z_in M_22
	//fadd( assembler, z_out, z_out, acc );
	// r5 = M_32
	//ldunif( assembler );

    "fadd rf6, rf6, r0 ; nop ; ldunif",

	// acc = w_in M_32
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// z_out += w_in M_32
	// z_out  = z_in M_02 + y_in M_12 + z_in M_22 + w_in M_32
	//fadd( assembler, z_out, z_out, acc );
	// r5 = M_03
	//ldunif( assembler );

    "fadd rf6, rf6, r0 ; nop ; ldunif",

	// w_s = x_in M_03
	//fmul( assembler, w_out, x_in, r(5) );
	// r5 = M_13
	//ldunif( assembler );

    "nop ; fmul rf7, rf0, r5 ; ldunif",

	// acc = y_in M_13
	//fmul( assembler, acc, y_in, r(5) );

    "nop ; fmul r0, rf1, r5",

	// w_out += y_in M_13
	// w_out  = x_in M_03 + y_in M_13
	//fadd( assembler, w_out, w_out, acc );
	// r5 = M_23
	//ldunif( assembler );

    "fadd rf7, rf7, r0 ; nop ; ldunif",

	// acc = z_in M_23
	//fmul( assembler, acc, z_in, r(5) );

    "nop ; fmul r0, rf2, r5",

	// w_out += z_in M_23
	// w_out  = x_in M_03 + y_in M_13 + z_in M_23
	//fadd( assembler, w_out, w_out, acc );
	// r5 = M_33
	//ldunif( assembler );

    "fadd rf7, rf7, r0 ; nop ; ldunif",

	// acc = w_in M_33
	//fmul( assembler, acc, w_in, r(5) );

    "nop ; fmul r0, rf3, r5",

	// w_out += w_in M_33
	// w_out  = x_in M_03 + y_in M_13 + z_in M_23 + w_in M_33
	//fadd( assembler, w_out, w_out, acc );

    "fadd rf7, rf7, r0 ; nop",

    //
    //END OF MATRIX
    //

    // calculate r4 = 1 / w_s - recip stores in r4
    //mov_addalu( assembler, rmagic(recip), w_s );

    "or recip, rf7, rf7             ; nop",

    // wait an instruction for the SFU to calculate and put result into r4

    "nop ; nop",

	// x_p = x_s / w_s * 0.5 * scale_p
	// acc_a = x_s / w_s
    //fmul( assembler, acc_a, x_s, r(4) );

    "nop ; fmul r0, rf4, r4",

    // acc_a = x_s / w_s * scale_p
	//fmul( assembler, acc_a, acc_a, scale_p );

    "nop ; fmul r0, r0, rf10",

    // x_p = x_s / w_s * scale_p * 0.5 * 256.0
	//fmul( assembler, x_p, acc_a, immfp2(-1 + 8) );

    "nop ; fmul rf8, r0, 0x43000000",

    // y_p = -y_s / w_s * scale_p * 0.5 * 256.0
	// acc_a = 0.0
    //fsub( assembler, acc_a, acc_a, acc_a );

    "fsub r0, r0, r0 ; nop",

	// acc_a = 0 - y_s =
	//fsub( assembler, acc_a, acc_a, y_s );

    "fsub r0, r0, rf5 ; nop",

	// acc_a = 1 / w_s (r4) * y_s
	//fmul( assembler, acc_a, acc_a, r(4) );

    "nop ; fmul r0, r0, r4",

	// acc_a = y_s / w_s * scale_p_y (separate Y scale, rf14)
	//fmul( assembler, acc_a, acc_a, scale_p_y );

    "nop ; fmul r0, r0, rf14",

	// y_p = y_s / w_s * scale_p_y * 0.5 * 256.0
	//fmul( assembler, y_p, acc_a, immfp2(-1 + 8) );

    "nop ; fmul rf9, r0, 0x43000000",

    // convert screen values to integer
	//ftoin( assembler, x_p, x_p );
	//ftoin( assembler, y_p, y_p );

    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; nop",

    // now write everything out to the vpm
	//stvpmv( assembler, immi(0), x_s );
	//stvpmv( assembler, immi(1), y_s );
	//stvpmv( assembler, immi(2), z_s );
	//stvpmv( assembler, immi(3), w_s );
	//stvpmv( assembler, immi(4), x_p );
	//stvpmv( assembler, immi(5), y_p );

    "stvpmv 0, rf4                  ; nop",
    "stvpmv 1, rf5                  ; nop",
    "stvpmv 2, rf6                  ; nop",
    "stvpmv 3, rf7                  ; nop",
    "stvpmv 4, rf8                  ; nop",
    "stvpmv 5, rf9                  ; nop",

    // this is at the end of Macoy's shader but it doesn't validate
    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/*
 * Clip-space coordinate shader -- a COPY of g_coordinate_shader_assembly
 * above, with exactly one change: w_m is read as a REAL 4th VPM input word
 * (offset 3) instead of being hardcoded to 1.0. draw.c selects it for every
 * needs_real_w draw: a combined draw whose vertices carry a w (glVertex4f)
 * or q (glTexCoord4f) other than 1, which the other coordinate/vertex
 * shaders' hardcoded "w_m = 1.0" would lose.
 */
static const char* g_coordinate_shader_clipspace_assembly[] = {
    "ldvpmv_in rf3, 3 ; nop", // w_m -- REAL clip-space w, not hardcoded 1.0

    "nop ; nop ; ldunifrf.rf10",

    "nop ; nop ; ldunifrf.rf14", // scale_p_y

    "ldvpmv_in rf0,  0 ; nop",
    "ldvpmv_in rf1,  1 ; nop",
    "ldvpmv_in rf2,  2 ; nop",

    "nop ; nop ; ldunif",

    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",

    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",

    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",

    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf7, rf7, r0 ; nop",

    "or recip, rf7, rf7             ; nop",

    "nop ; nop",

    "nop ; fmul r0, rf4, r4",

    "nop ; fmul r0, r0, rf10",

    "nop ; fmul rf8, r0, 0x43000000",

    "fsub r0, r0, r0 ; nop",

    "fsub r0, r0, rf5 ; nop",

    "nop ; fmul r0, r0, r4",

    "nop ; fmul r0, r0, rf14",

    "nop ; fmul rf9, r0, 0x43000000",

    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; nop",

    "stvpmv 0, rf4                  ; nop",
    "stvpmv 1, rf5                  ; nop",
    "stvpmv 2, rf6                  ; nop",
    "stvpmv 3, rf7                  ; nop",
    "stvpmv 4, rf8                  ; nop",
    "stvpmv 5, rf9                  ; nop",

    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/*
 * Untextured/flat-color fragment shader. Same output convention as
 * g_fragment_shader_assembly (rf7/rf8/rf9/rf10 = red/green/blue/alpha_out,
 * packed to tlb via vfpack), but with the entire texture path removed --
 * no ldvary, no wrtmuc, no TMU read/unpack. Color comes straight from 4
 * uniforms (r,g,b,a as floats, the same mechanism the MVP matrix uses)
 * loaded directly into the output registers via ldunifrf -- no
 * intermediate r5 hop needed since there's nothing to compute, just
 * move-and-pack. This is the GL equivalent of rendering with texturing
 * disabled and the current color applied flat across the primitive; a
 * per-vertex color needs a varying, which is what the smooth variants do.
 *
 * ldunifrf has the same 1-cycle signal latency as ldunif/ldvary (result
 * lands at the START of the NEXT instruction, not the one that issued
 * it) -- satisfied here since rf7..rf10 are each loaded in their own
 * instruction and not read until the vfpack several instructions after
 * the last load.
 *
 * THRSW protocol: per MESA's own compiler (broadcom/compiler/nir_to_vir.c's
 * vir_emit_last_thrsw, cross-checked against broadcom/compiler/
 * qpu_validate.c's qpu_validate_block), a threaded (4-way-threadable)
 * fragment shader's "last thread switch" must be signalled by TWO
 * CONSECUTIVE thrsw instructions, and the program must contain at least
 * one MORE thrsw afterward marking actual thread termination -- 3 total,
 * minimum, in that shape. g_fragment_shader_assembly above follows this
 * (thrsw+thrsw back-to-back at the TMU write, one more at the final tlb
 * write) as a side effect of its texture-fetch latency-hiding, which makes
 * it easy to miss in a shader with no TMU section to hang it on.
 * qpu_validate.c's check for this ("No program-end THRSW found") is
 * present in the real MESA source but commented out in this project's
 * ported v3d_assembler.h, so v3d_qpu_validate() does NOT catch a missing
 * thrsw here.
 *
 * The consecutive pair must also sit >=3 instructions before the final
 * thrsw (qpu_validate.c's in_thrsw_delay_slots check) -- the textured
 * shader satisfies this naturally (13 instructions of real TMU work in
 * between); this shader has no such work, so a single filler nop
 * instruction after the pair makes up the required gap (pair at
 * instructions 4-5, final thrsw at instruction 7: 7-4=3, satisfies ">=3").
 */
static const char* g_fragment_shader_untextured_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3)

    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2 (must be consecutive)
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw

    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw (gap from the pair is exactly 3)
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * Untextured + fog. Builds directly on the untextured/flat-color shader
 * above (same 4 ldunifrf uniform loads for the base color, same thrsw
 * protocol) plus a fog blend.
 *
 * Fog colour and the mode coefficients are real uniforms (glFogfv/glFogf-
 * driven, via context->backend.fog_r/g/b and the fog mode/start/end/
 * density, converted CPU-side in draw.c, so the fragment shader needs no
 * second uniform stream) -- see the block below for the formula. The factor
 * is clamped to [0,1] because GL_FOG clamps an out-of-range fragment to the
 * fog colour or to unfogged rather than extrapolating past either. The blend
 * itself is
 * out = fogColor + fogFactor*(baseColor - fogColor), matching GL_FOG's
 * mix(fogColor, baseColor, fogFactor). Alpha is deliberately left
 * unblended (rf10 untouched) -- GL_FOG never fogs alpha.
 */
static const char* g_fragment_shader_untextured_fog_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = base red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = base green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = base blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3) -- never fogged
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf3/rf4/rf5 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",             // A
    "nop ; nop ; ldunifrf.rf4",             // B
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // linear factor
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",             // C*c + D*c*c
    "or exp, rf4, rf4 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf4",             // M
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",             // 1-M
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",             // fog factor
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // clamped to [0,1]
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop",

    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw

    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * Untextured + alpha test, GL_GEQUAL. Builds on the untextured shader
 * (same 4 ldunifrf base-color loads, same thrsw protocol) plus a fragment
 * discard.
 *
 * V3D has no dedicated "discard" instruction -- confirmed by tracing MESA's
 * actual compiler (broadcom/compiler/nir_to_vir.c's nir_intrinsic_terminate_if,
 * the real implementation behind GLSL's "discard"/OpenGL's alpha test, both
 * lower to the same mechanism): a comparison sets a flag via `fcmp` +
 * `.pushc`, then `setmsf` conditionally clears the per-sample coverage mask
 * (SETMSF = "set multi-sample flags") when that flag says the test failed.
 * The eventual `vfpack`/tlb write instructions still execute unconditionally
 * in the code -- discard works by making that write a no-op for cleared
 * samples, not by skipping instructions.
 *
 * Exact sequence mirrors MESA's own `ntq_emit_comparison`'s `nir_op_fge32`
 * case (`alpha >= threshold`, the standard GL_GEQUAL-style alpha test) and
 * `nir_intrinsic_terminate_if`'s conditional SETMSF verbatim, not invented
 * from scratch: `fcmp.pushc -, threshold, alpha` (operands deliberately
 * reversed vs. the source comparison -- FCMP(b,a) for "a>=b", matching
 * MESA's own vir_FCMP_dest(nop, src1, src0) call for fge32) sets the flag
 * such that IFA means "alpha >= threshold" (keep), IFNA means "alpha <
 * threshold" (discard) -- cond_invert=false for fge32 in MESA's own table,
 * so IFA is the true/keep condition, IFNA is what SETMSF conditions on here.
 * "-" is V3D_QPU_WADDR_NOP (`waddr_names[6]` in this ported assembler) --
 * the "discard the result, I only want the flag/mask side-effect"
 * destination, matching MESA's own `vir_nop_reg()` used for both FCMP's and
 * SETMSF's destinations.
 *
 * The threshold is a uniform (context->backend.alpha_ref, glAlphaFunc-
 * driven, others.c), so this shader keeps a fragment when alpha >= ref.
 * The other comparison functions have their own variants below.
 */
static const char* g_fragment_shader_untextured_alphatest_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3)
    "nop ; nop ; ldunifrf.rf15", // rf15 = alpha test threshold (uniform 4)

    "fcmp.pushc -, rf15, rf10 ; nop",        // flags = FCMP(threshold, alpha); IFA true means alpha >= threshold
    "setmsf.ifna -, 0 ; nop",                // discard (clear sample mask) when alpha < threshold

    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * GL_GREATER alpha test, untextured. See the untextured GEQUAL variant's
 * own comment above for the full fcmp/setmsf mechanism derivation from
 * MESA's ntq_emit_comparison/nir_intrinsic_terminate_if.
 *
 * Keep condition is "alpha > threshold" (strict), not "alpha >= threshold"
 * -- FCMP only computes a >=-style comparison, so this is built from that
 * by testing the OPPOSITE direction and inverting which flag state
 * discards: `fcmp.pushc -, alpha, threshold` sets IFA true when
 * threshold >= alpha, i.e. when alpha <= threshold -- exactly the DISCARD
 * condition for GL_GREATER. So `setmsf.ifa` (not `.ifna`) clears the
 * sample mask on THAT flag state, keeping only alpha > threshold. This is
 * the GEQUAL shader's two lines with the fcmp operand order swapped
 * (rf10,rf15 instead of rf15,rf10) and .ifna flipped to .ifa.
 */
static const char* g_fragment_shader_untextured_alphatest_greater_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3)
    "nop ; nop ; ldunifrf.rf15", // rf15 = alpha test threshold (uniform 4)

    "fcmp.pushc -, rf10, rf15 ; nop", // flags = FCMP(alpha, threshold); IFA true means threshold >= alpha (i.e. alpha <= threshold)
    "setmsf.ifa -, 0 ; nop",          // discard (clear sample mask) when alpha <= threshold; keep when alpha > threshold

    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw

    /*
     * PASSTHROUGH DEPTH WRITE -- without it, alpha-discarded fragments
     * still write depth.
     *
     * Alpha test here is a QPU-side discard (the setmsf above), but the FEP
     * commits depth before the QPU ever runs, so the discard would kill
     * only colour -- the depth stamp has already happened. Disabling early
     * Z does not help: it only moves WHEN the FEP writes, not WHO writes.
     * Per MESA's emit_frag_end, the shader must take over the Z write
     * itself, which is what makes it respect the coverage mask.
     *
     * `tlbu` (not `tlb`) is required: the TLB config is a shift register
     * preloaded with 0xffffffff, and a bare `tlb` write consumes the
     * default 0xff = "normal colour". Writing tlbu pulls a 32-bit config
     * word from the FRAGMENT UNIFORM STREAM instead -- draw.c appends
     * 0xffffff84 for exactly this instruction (TLB_TYPE_DEPTH (2<<6) |
     * TLB_V42_DEPTH_TYPE_INVARIANT (0<<3) | TLB_SAMPLE_MODE_PER_PIXEL
     * (1<<2), | 0xffffff00). INVARIANT means "take Z from the FEP", i.e.
     * a passthrough -- the shader does not compute a new depth, it just
     * routes the existing one through the QPU so the discard applies. The
     * source operand is therefore ignored; rf10 is used only because it
     * is a live register here.
     *
     * PLACEMENT IS LOAD-BEARING and the assembler CANNOT check it: the
     * SETMSF_AFTER_TLB_Z_WRITE rule exists (v3d_assembler.h:5928) but is
     * dead code in this port (first_tlb_z_write is initialised to
     * numInstructions+1 and the line that lowers it is commented out), so
     * a wrong order assembles, packs and validates clean and fails only on
     * hardware. It must sit AFTER the setmsf (a discard after the Z write
     * would re-create the very defect) and BEFORE the colour vfpacks (a TLB
     * write cannot share an instruction with another TLB op, and a
     * uniform-consuming instruction cannot sit in the thrend delay slots).
     * That leaves exactly this slot.
     *
     * The two colour vfpacks below get the default colour config, because
     * the config shift register refills with 0xff from the top after the
     * word above is consumed.
     */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config word comes from the uniform stream

    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * ===================================================================
 * REMAINING alpha_func VARIANTS, untextured
 * ===================================================================
 *
 * The two shaders above cover GL_GEQUAL and GL_GREATER. Everything below
 * covers the other four comparison functions that need a shader
 * (GL_ALWAYS needs none -- draw.c clears the alphatest predicate for it).
 *
 * THE MECHANISM, stated once here for all 15 variants (5 funcs x 3
 * shapes; the textured and textured+smooth families repeat these same
 * discard blocks against their own texture-fetch preambles):
 *
 * FCMP computes a >=-style comparison and pushes it to the flags:
 * `fcmp.pushc -, X, Y` sets IFA true when Y >= X. Both operand orders and
 * both setmsf conditions are therefore needed to cover the four
 * inequalities, and the four combinations are exactly:
 *
 *   fcmp(rf15,rf10) IFA<=>alpha>=ref  setmsf.ifna  keep alpha>=ref  GEQUAL
 *   fcmp(rf15,rf10) IFA<=>alpha>=ref  setmsf.ifa   keep alpha< ref  LESS
 *   fcmp(rf10,rf15) IFA<=>alpha<=ref  setmsf.ifa   keep alpha> ref  GREATER
 *   fcmp(rf10,rf15) IFA<=>alpha<=ref  setmsf.ifna  keep alpha<=ref  LEQUAL
 *
 * So LESS is the GEQUAL shader with its setmsf condition inverted, and
 * LEQUAL is the GREATER shader with its setmsf condition inverted --
 * nothing else about either shader changes.
 *
 * EQUAL/NOTEQUAL cannot come from FCMP's ordering at all; they need the
 * zero flag. The ported assembler supports it -- v3d_assembler.h's
 * pf_names[] carries ".pushz"/".pushn" alongside ".pushc", and
 * v3d_qpu_flags_pack ORs the enum straight into the COND field.
 * `fcmp.pushz` is also precisely what MESA emits for nir_op_feq32/fneu32
 * (ntq_emit_comparison, nir_to_vir.c): FCMP + PUSHZ, with the not-equal
 * case inverting the resulting condition rather than emitting a subtract.
 * Operand order is irrelevant for equality, so these keep the GEQUAL
 * shader's (rf15, rf10) order for diff-ability against it.
 *
 * GL_NEVER discards unconditionally and needs no comparison -- a bare
 * `setmsf -, 0`. It deliberately still executes the `ldunifrf.rf15`
 * threshold load it does not use: draw.c writes the alpha_ref uniform for
 * every draw where alphatest/smooth_alphatest is set, and keeping the
 * uniform-consumption sequence byte-identical across the whole alphatest
 * family keeps this variant from desynchronising the fragment uniform
 * stream. One dead instruction is a cheap price for that.
 */

/* GL_LESS, untextured: GEQUAL's fcmp operand order, inverted setmsf. */
static const char* g_fragment_shader_untextured_alphatest_less_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3)
    "nop ; nop ; ldunifrf.rf15", // rf15 = alpha test threshold (uniform 4)

    "fcmp.pushc -, rf15, rf10 ; nop", // flags = FCMP(threshold, alpha); IFA true means alpha >= threshold
    "setmsf.ifa -, 0 ; nop",          // discard when alpha >= threshold; keep when alpha < threshold

    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* GL_LEQUAL, untextured: GREATER's fcmp operand order, inverted setmsf. */
static const char* g_fragment_shader_untextured_alphatest_lequal_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3)
    "nop ; nop ; ldunifrf.rf15", // rf15 = alpha test threshold (uniform 4)

    "fcmp.pushc -, rf10, rf15 ; nop", // flags = FCMP(alpha, threshold); IFA true means alpha <= threshold
    "setmsf.ifna -, 0 ; nop",         // discard when alpha > threshold; keep when alpha <= threshold

    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* GL_EQUAL, untextured: zero flag via fcmp.pushz, discard when NOT equal. */
static const char* g_fragment_shader_untextured_alphatest_equal_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3)
    "nop ; nop ; ldunifrf.rf15", // rf15 = alpha test threshold (uniform 4)

    "fcmp.pushz -, rf15, rf10 ; nop", // flags = FCMP(threshold, alpha) pushing Z; IFA true means alpha == threshold
    "setmsf.ifna -, 0 ; nop",         // discard when alpha != threshold; keep when equal

    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* GL_NOTEQUAL, untextured: same zero flag, opposite setmsf condition. */
static const char* g_fragment_shader_untextured_alphatest_notequal_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3)
    "nop ; nop ; ldunifrf.rf15", // rf15 = alpha test threshold (uniform 4)

    "fcmp.pushz -, rf15, rf10 ; nop", // flags = FCMP(threshold, alpha) pushing Z; IFA true means alpha == threshold
    "setmsf.ifa -, 0 ; nop",          // discard when alpha == threshold; keep when not equal

    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* GL_NEVER, untextured: unconditional discard, no comparison. The unused
 * ldunifrf.rf15 is deliberate -- see the family comment above. */
static const char* g_fragment_shader_untextured_alphatest_never_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3)
    "nop ; nop ; ldunifrf.rf15", // rf15 = alpha test threshold (uniform 4, deliberately unread)

    "setmsf -, 0 ; nop",         // discard every fragment, unconditionally

    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * Textured + flat-shaded, modulated by glColor. g_fragment_shader_assembly
 * samples the texture and packs it straight to the tile buffer with no
 * multiply against any colour, so a flat-shaded textured draw needs this
 * variant to pick up glColor the way the smooth path
 * (g_fragment_shader_textured_smooth_assembly) does per vertex. This is
 * the terminal "textured, flat-shaded, nothing else active" shader in
 * draw.c's fragment dispatch.
 *
 * The texture fetch and 4-uniform colour multiply (through the alpha
 * multiply), then the plain vfpack/thrsw ending. The four colour uniforms multiply rf7/rf8/rf9/rf10 in stream
 * order; draw.c writes fixed_color's RED bits into the word that
 * multiplies rf7 and its BLUE bits into the word that multiplies rf9,
 * matching the texture sample's own hardware channel layout rather than
 * fixed_color's logical order -- see draw.c's own comment there.
 */
static const char* g_fragment_shader_textured_colormod_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",

    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf3",


    "nop ; nop ; ldunifrf.rf5", // rf5 = colour RED multiplier (uniform 0)
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5", // rf7 = texel.r * colour.r
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5", // rf8 = texel.g * colour.g
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf24", // rf9 = texel.b * colour.b
    "nop ; fmul rf10, rf3.h, rf24", // rf10 = tex_alpha * color_alpha

    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * TEXTURED, FLAT, GL_BLEND. Derived from textured_colormod.
 * rf7/rf8/rf9/rf10 are red/green/blue/alpha: uniform 0 is fixed_color's byte 0,
 * which is red, and it multiplies rf7.
 */
static const char* g_fragment_shader_textured_colormod_envblend_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",

    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf3",


    /* GL_BLEND: Cv = Cp + Cs*(Cc - Cp), a lerp between the primary colour and
     * the environment colour, so the result is in [0,1] with no clamp. All
     * four Cp words are read before the three Cc words, because that is the
     * order draw.c writes them and the stream is positional. */
    "nop ; nop ; ldunifrf.rf5",
    "nop ; nop ; ldunifrf.rf6",
    "nop ; nop ; ldunifrf.rf11",
    "nop ; nop ; ldunifrf.rf12",
    "nop ; nop ; ldunifrf.rf13",
    "nop ; nop ; ldunifrf.rf14",
    "nop ; nop ; ldunifrf.rf15",
    "fsub rf13, rf13, rf5 ; nop",
    "fsub rf14, rf14, rf6 ; nop",
    "fsub rf15, rf15, rf11 ; nop",
    "nop ; fmul r0, rf4.l, rf13",
    "nop ; fmul r1, rf4.h, rf14",
    "nop ; fmul r2, rf3.l, rf15",
    "fadd rf7, rf5, r0 ; nop",
    "fadd rf8, rf6, r1 ; nop",
    "fadd rf9, rf11, r2 ; nop",
    "nop ; fmul rf10, rf3.h, rf12",

    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};


/*
 * TEXTURED, FLAT, GL_ADD. Derived from textured_colormod.
 * rf7/rf8/rf9/rf10 are red/green/blue/alpha: uniform 0 is fixed_color's byte 0,
 * which is red, and it multiplies rf7.
 */
static const char* g_fragment_shader_textured_colormod_envadd_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",

    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf3",


    /* GL_ADD: Cv = Cp + Cs, Av = Ap * As. 1.0 is materialised FIRST so each
     * fmin sits four instructions after the fadd that fills its register. */
    "or rf11, 0x3f800000, 0x3f800000 ; nop",
    "nop ; nop ; ldunifrf.rf5",
    "fadd rf7, rf5, rf4.l ; nop ; ldunifrf.rf5",
    "fadd rf8, rf5, rf4.h ; nop ; ldunifrf.rf5",
    "fadd rf9, rf5, rf3.l ; nop ; ldunifrf.rf24",
    "nop ; fmul rf10, rf3.h, rf24",
    /* GL clamps the result, and ADD is the one mode that can exceed 1. The
     * alpha is a product of two [0,1] values and needs none. */
    "fmin rf7, rf7, rf11 ; nop",
    "fmin rf8, rf8, rf11 ; nop",
    "fmin rf9, rf9, rf11 ; nop",

    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};


/*
 * TEXTURED, FLAT, GL_DECAL (a texture with alpha). The envadd shader above with
 * GL 1.1's DECAL combine: Cv = Cf + At * (Ct - Cf), Av = Af -- the fragment
 * colour where the texel is clear, the texel where it is opaque. Consumes the
 * same four colour uniforms in the same order (r, g, b, a). An RGB texture
 * (At = 1) never comes here: DECAL is REPLACE for it, which draw.c draws with
 * the cheaper white-primary trick.
 */
static const char* g_fragment_shader_textured_colormod_envdecal_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",

    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf3",

    "nop ; nop ; ldunifrf.rf5",                 /* Cf, channel 0 */
    "fsub r0, rf4.l, rf5 ; nop",
    "nop ; fmul r0, r0, rf3.h",
    "fadd rf7, rf5, r0 ; nop ; ldunifrf.rf5",   /* channel 1 */
    "fsub r0, rf4.h, rf5 ; nop",
    "nop ; fmul r0, r0, rf3.h",
    "fadd rf8, rf5, r0 ; nop ; ldunifrf.rf5",   /* channel 2 */
    "fsub r0, rf3.l, rf5 ; nop",
    "nop ; fmul r0, r0, rf3.h",
    "fadd rf9, rf5, r0 ; nop ; ldunifrf.rf10",  /* Av = Af */

    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};


/*
 * Smooth (GL_SMOOTH, per-vertex color), untextured only. A modified copy
 * of g_vertex_shader_assembly above, not an in-place edit of it, so that
 * shader stays available unchanged. Two things differ from the textured
 * vertex shader:
 *  - Input VPM offsets 3-6 read color (r,g,b,a) instead of offsets 3-4
 *    reading texcoord (s,t) -- one instruction per component instead of
 *    two, held in rf11/rf12/rf14/rf15 (free/untouched by the
 *    matrix-multiply section below, the same registers that held s/t).
 *  - Output VPM slots 4-7 write that same color straight through
 *    (unmodified passthrough, exactly like s/t's own passthrough) instead
 *    of slots 4-5 writing s/t.
 * The entire matrix-multiply core (x_s/y_s/z_s/w_s, x_p/y_p screen
 * conversion, z_sc) is IDENTICAL, byte-for-byte, to that shader --
 * copied, not re-derived, so a transcription error cannot creep into the
 * one part of this shader that is unrelated to what changes.
 *
 * The VPM segment-size fields (vertex_shader_output/input_vpm_segment_size
 * in the shader state record, draw.c) are reused unchanged from the
 * textured variant (2 and 1 respectively): this shader's raw output word
 * count (8: x_p,y_p,z_sc,1/w,r,g,b,a) still fits the capacity "2" provides
 * per MESA's own v3d compiler formula (`broadcom/compiler/vir.c`'s
 * `align(vpm_output_size, 8) / 8` and `v3d_nir_lower_io.c`'s
 * `v3d_nir_setup_vpm_layout_vs`).
 *
 * The COORDINATE shader (g_coordinate_shader_assembly above) is NOT
 * duplicated for this variant: its body only reads/writes position (VPM
 * offsets 0-2 in, slots 0-5 out: x_s/y_s/z_s/w_s/x_p/y_p), never texcoord
 * or color, and the binning pass it serves needs no per-fragment color.
 * COORDINATE_TEXTURED is reused as-is for smooth shading.
 */
static const char* g_vertex_shader_smooth_assembly[] =
{
    "or rf3, 0x3f800000, 0x3f800000 ; nop", // w_m = 1.0

    "nop ; nop ; ldunifrf.rf10", // scale_p

    /* Separate Y-axis screen-space scale -- rf16, since rf14/15 are
     * already taken by color b/a in this variant (see
     * g_vertex_shader_assembly's own comment). */
    "nop ; nop ; ldunifrf.rf16", // scale_p_y

    "ldvpmv_in rf0,  0 ; nop", // x_m
    "ldvpmv_in rf1,  1 ; nop", // y_m
    "ldvpmv_in rf2,  2 ; nop", // z_m

    /* Color (r,g,b,a), held across the matrix-multiply section exactly
     * like s/t -- these 4 registers are never touched below. */
    "ldvpmv_in rf11,  3 ; nop", // color r
    "ldvpmv_in rf12,  4 ; nop", // color g
    "ldvpmv_in rf14,  5 ; nop", // color b
    "ldvpmv_in rf15,  6 ; nop", // color a

    /* Matrix multiply -- byte-for-byte identical to g_vertex_shader_assembly. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd recip, rf7, r0 ; nop",

    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf16", // scale_p_y, not the shared scale_p
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values -- so these two reads must stay the LAST ldunif* in this
     * shader. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf0",          // viewport z scale  (context->sz)
    "nop ; fmul rf13, rf13, rf0 ; ldunifrf.rf1",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf1 ; nop",

    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",
    "stvpmv 4, rf11 ; nop", // color r
    "stvpmv 5, rf12 ; nop", // color g
    "stvpmv 6, rf14 ; nop", // color b
    "stvpmv 7, rf15 ; nop", // color a

    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/*
 * Fragment side of smooth/untextured shading. Reads 4 varyings (r,g,b,a,
 * written by g_vertex_shader_smooth_assembly above at VPM slots 4-7) using
 * the SAME per-varying perspective-correction reconstruction
 * g_fragment_shader_assembly uses for s/t (ldvary -> fmul by
 * rf0/payload_w -> fadd with r5/reconstruction constant) -- just done 4
 * times, sequentially, with no overlap/pipelining between them (unlike
 * that textured shader's s/t reconstruction, which pipelines the last
 * instruction of one varying with the first of the next). The simpler,
 * unpipelined shape is deliberate.
 *
 * No TMU access anywhere in this shader (no texture, so nothing to fetch),
 * so it carries the thrsw protocol explicitly: two consecutive thrsw
 * (last-thread signal), then a >=3-instruction gap, then one final
 * thread-end thrsw at the tlb write -- structurally identical to
 * g_fragment_shader_untextured_assembly above, just with 12 varying-
 * reconstruction instructions in place of 4 ldunifrf loads.
 */
static const char* g_fragment_shader_untextured_smooth_assembly[] = {
    "nop ; nop ; ldvary.r0",   // load r/w
    "nop ; fmul r1, r0, rf0",  // r1 = (r/w) * w
    "fadd rf7, r1, r5 ; nop", // rf7 = true red

    "nop ; nop ; ldvary.r0",   // load g/w
    "nop ; fmul r1, r0, rf0",  // r1 = (g/w) * w
    "fadd rf8, r1, r5 ; nop", // rf8 = true green

    "nop ; nop ; ldvary.r0",   // load b/w
    "nop ; fmul r1, r0, rf0",  // r1 = (b/w) * w
    "fadd rf9, r1, r5 ; nop", // rf9 = true blue

    "nop ; nop ; ldvary.r0",   // load a/w
    "nop ; fmul r1, r0, rf0",  // r1 = (a/w) * w
    "fadd rf10, r1, r5 ; nop", // rf10 = true alpha

    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw (pair at instr 13, final at 16: 16-13=3)

    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * Combined GL_MODULATE vertex shader -- texture sampled, then multiplied
 * by per-vertex smooth color, both in one draw call.
 *
 * A modified copy of g_vertex_shader_assembly, again a COPY rather than an
 * in-place edit. Reads BOTH texcoord (s,t, VPM input offsets 3-4, held in
 * rf11/rf12 exactly like that shader) AND color (r,g,b,a, input offsets
 * 5-8, held in rf14/rf15/rf16/rf17 -- free/untouched by the
 * matrix-multiply core, same as every other variant's held-register
 * choice). Output VPM slots 4-5 write s/t, slots 6-9 write r/g/b/a --
 * straight passthrough, matching every other varying's treatment. The
 * matrix-multiply core itself is copied verbatim.
 *
 * VPM SEGMENT SIZES: this shader's raw INPUT word count is 9 (3 position +
 * 2 texcoord + 4 color), the only variant here to exceed 8 words of
 * per-vertex input; every other one (5 words for textured, 7 for smooth)
 * fits a single 8-word VPM sector, so `vertex_shader_input_vpm_segment_
 * size` can stay at 1 for them. Per MESA's sizing formula
 * (`broadcom/compiler/vir.c`: `align(word_count, 8) / 8`), 9 words needs
 * TWO sectors, so draw.c's gl_EmitPrimitiveV3D sets
 * `vertex_shader_input_vpm_segment_size = 2` for this variant (see that
 * function's own comment). The output word count (10: 4 fixed + 6 varying)
 * needs exactly 2 sectors by the same formula, which is what every other
 * variant's OUTPUT segment size already is, so only the input changes.
 * Unlike the others, this shader's segment sizes are exactly what the
 * formula requires rather than comfortably above it.
 */
static const char* g_vertex_shader_smooth_textured_assembly[] =
{
    "or rf3, 0x3f800000, 0x3f800000 ; nop", // w_m = 1.0

    "nop ; nop ; ldunifrf.rf10", // scale_p

    /* Separate Y-axis screen-space scale -- rf18, since rf14-17 are
     * already taken by color r/g/b/a in this variant. */
    "nop ; nop ; ldunifrf.rf18", // scale_p_y

    "ldvpmv_in rf0,  0 ; nop", // x_m
    "ldvpmv_in rf1,  1 ; nop", // y_m
    "ldvpmv_in rf2,  2 ; nop", // z_m

    "ldvpmv_in rf11,  3 ; nop", // s
    "ldvpmv_in rf12,  4 ; nop", // t
    "ldvpmv_in rf14,  5 ; nop", // color r
    "ldvpmv_in rf15,  6 ; nop", // color g
    "ldvpmv_in rf16,  7 ; nop", // color b
    "ldvpmv_in rf17,  8 ; nop", // color a

    /* Matrix multiply -- byte-for-byte identical to g_vertex_shader_assembly. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd recip, rf7, r0 ; nop",

    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf18", // scale_p_y, not the shared scale_p
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values -- so these two reads must stay the LAST ldunif* in this
     * shader. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf0",          // viewport z scale  (context->sz)
    "nop ; fmul rf13, rf13, rf0 ; ldunifrf.rf1",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf1 ; nop",

    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",
    "stvpmv 4, rf11 ; nop", // s
    "stvpmv 5, rf12 ; nop", // t
    "stvpmv 6, rf14 ; nop", // color r
    "stvpmv 7, rf15 ; nop", // color g
    "stvpmv 8, rf16 ; nop", // color b
    "stvpmv 9, rf17 ; nop", // color a

    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/*
 * THE SKINNED SHADERS (GL_ARB_vertex_blend, GL_ARB_matrix_palette; draw.c,
 * D_SR_SKIN): the smooth, smooth-textured and coordinate shaders with the
 * position replaced by sum(w_k x M_k x (x,y,z,1)) in eye space, w by sum(w_k),
 * and the matrix multiply then reading the PROJECTION, not the combined
 * matrix. M_k is three 16-byte rows (a 3x4) of the palette draw.c copies into
 * GPU memory, at base + (index & 63) x 48; the mask keeps an idle lane's
 * reads inside it. Each row is one TMUAU vec4 read (config 0xFFFFFFFC from
 * the stream) taken with four LDTMU before the next: four result words at a
 * time is what a 4-way threaded shader may have outstanding (16 / threads),
 * and with no THRSW before the end each LDTMU waits for its data.
 *
 * The uniform stream (draw.c, d_SkinUniforms): scale_p, scale_p_y, the
 * palette address, the index mask and fill, c0-c3, a0-a3, b0-b3
 * (w_k = a_k w_in_k + b_k (1 - c . w_in): the active units and
 * GL_WEIGHT_SUM_UNITY_ARB), twelve TMU configs, the 16 projection values,
 * then z_scale and z_offset, which the coordinate shader does not read.
 * Inputs after the base shader's: four weights, then the four indices as one
 * word, unit k in bits 8k-8k+7, which keeps the textured shader in two VPM
 * sectors.
 */
static const char* g_vertex_shader_smooth_skin_assembly[] =
{
    "nop ; nop ; ldunifrf.rf10",
    "nop ; nop ; ldunifrf.rf16",
    "ldvpmv_in rf0,  0 ; nop",
    "ldvpmv_in rf1,  1 ; nop",
    "ldvpmv_in rf2,  2 ; nop",
    "ldvpmv_in rf11,  3 ; nop",
    "ldvpmv_in rf12,  4 ; nop",
    "ldvpmv_in rf14,  5 ; nop",
    "ldvpmv_in rf15,  6 ; nop",
    /* Skinning: the weights, and the palette indices in one word. */
    "ldvpmv_in rf19, 7 ; nop",
    "ldvpmv_in rf20, 8 ; nop",
    "ldvpmv_in rf21, 9 ; nop",
    "ldvpmv_in rf22, 10 ; nop",
    "ldvpmv_in rf23, 11 ; nop",
    "nop ; nop ; ldunifrf.rf27",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf25",
    /* S = c . w_in, then rf13 = S - 1 */
    "nop ; nop ; ldunifrf.rf4",
    "nop ; nop ; ldunifrf.rf5",
    "nop ; nop ; ldunifrf.rf6",
    "nop ; nop ; ldunifrf.rf7",
    "nop ; fmul r0, rf4, rf19",
    "nop ; fmul r1, rf5, rf20",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf21",
    "fadd r0, r0, r1 ; fmul r1, rf7, rf22",
    "fadd r0, r0, r1 ; nop",
    "fsub rf13, r0, 0x3f800000 ; nop",
    /* w_k = a_k w_in_k + b_k (1 - S) */
    "nop ; nop ; ldunifrf.rf4",
    "nop ; nop ; ldunifrf.rf5",
    "nop ; nop ; ldunifrf.rf6",
    "nop ; nop ; ldunifrf.rf7",
    "nop ; fmul rf19, rf19, rf4",
    "nop ; fmul rf20, rf20, rf5",
    "nop ; fmul rf21, rf21, rf6",
    "nop ; fmul rf22, rf22, rf7",
    "nop ; nop ; ldunif",
    "nop ; fmul r0, r5, rf13 ; ldunif",
    "fsub rf19, rf19, r0 ; fmul r0, r5, rf13 ; ldunif",
    "fsub rf20, rf20, r0 ; fmul r0, r5, rf13 ; ldunif",
    "fsub rf21, rf21, r0 ; fmul r0, r5, rf13",
    "fsub rf22, rf22, r0 ; nop",
    /* rf9 = 16, rf8 = 32 (row offsets), rf3 = 63 (the index mask) */
    "or rf9, 1, 1 ; nop",
    "shl rf9, rf9, 4 ; nop",
    "shl rf8, rf9, 1 ; nop",
    "or rf3, 15, 15 ; nop",
    "shl rf3, rf3, 2 ; nop",
    "or rf3, rf3, 3 ; nop",
    /* matrix k's address: base + (index k & 63) * 48, index k in bits
     * 8k-8k+7 of the word, the bytes the array lacks taken from the
     * current indices; a shift of -8 is 24 (the low five bits) */
    "and rf23, rf23, rf24 ; nop",
    "or rf23, rf23, rf25 ; nop",
    "shr r0, rf23, -8 ; nop",
    "and r0, r0, rf3 ; nop",
    "shl r1, r0, 5 ; nop",
    "shl r0, r0, 4 ; nop",
    "add r0, r0, r1 ; nop",
    "add rf26, r0, rf27 ; nop",
    "shr r0, rf23, rf9 ; nop",
    "and r0, r0, rf3 ; nop",
    "shl r1, r0, 5 ; nop",
    "shl r0, r0, 4 ; nop",
    "add r0, r0, r1 ; nop",
    "add rf25, r0, rf27 ; nop",
    "shr r0, rf23, 8 ; nop",
    "and r0, r0, rf3 ; nop",
    "shl r1, r0, 5 ; nop",
    "shl r0, r0, 4 ; nop",
    "add r0, r0, r1 ; nop",
    "add rf24, r0, rf27 ; nop",
    "and r0, rf23, rf3 ; nop",
    "shl r1, r0, 5 ; nop",
    "shl r0, r0, 4 ; nop",
    "add r0, r0, r1 ; nop",
    "add rf23, r0, rf27 ; nop",
    "sub rf28, rf28, rf28 ; nop",
    "sub rf29, rf29, rf29 ; nop",
    "sub rf30, rf30, rf30 ; nop",
    /* eye += w_k (row r . (x,y,z,1)), one 16-byte row at a time */
    "or tmuau, rf23, rf23 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf19",
    "fadd rf28, rf28, r0 ; nop",
    "add tmuau, rf23, rf9 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf19",
    "fadd rf29, rf29, r0 ; nop",
    "add tmuau, rf23, rf8 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf19",
    "fadd rf30, rf30, r0 ; nop",
    "or tmuau, rf24, rf24 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf20",
    "fadd rf28, rf28, r0 ; nop",
    "add tmuau, rf24, rf9 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf20",
    "fadd rf29, rf29, r0 ; nop",
    "add tmuau, rf24, rf8 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf20",
    "fadd rf30, rf30, r0 ; nop",
    "or tmuau, rf25, rf25 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf21",
    "fadd rf28, rf28, r0 ; nop",
    "add tmuau, rf25, rf9 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf21",
    "fadd rf29, rf29, r0 ; nop",
    "add tmuau, rf25, rf8 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf21",
    "fadd rf30, rf30, r0 ; nop",
    "or tmuau, rf26, rf26 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf22",
    "fadd rf28, rf28, r0 ; nop",
    "add tmuau, rf26, rf9 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf22",
    "fadd rf29, rf29, r0 ; nop",
    "add tmuau, rf26, rf8 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf22",
    "fadd rf30, rf30, r0 ; nop",
    /* w = sum of the weights; the eye position into rf0-rf3 */
    "fadd r0, rf19, rf20 ; nop",
    "fadd r0, r0, rf21 ; nop",
    "fadd rf3, r0, rf22 ; nop",
    "or rf0, rf28, rf28 ; nop",
    "or rf1, rf29, rf29 ; nop",
    "or rf2, rf30, rf30 ; nop",
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd recip, rf7, r0 ; nop",
    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf16",
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    "nop ; nop ; ldunifrf.rf0",
    "nop ; fmul rf13, rf13, rf0 ; ldunifrf.rf1",
    "fadd rf13, rf13, rf1 ; nop",
    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",
    "stvpmv 4, rf11 ; nop",
    "stvpmv 5, rf12 ; nop",
    "stvpmv 6, rf14 ; nop",
    "stvpmv 7, rf15 ; nop",
    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

static const char* g_vertex_shader_smooth_textured_skin_assembly[] =
{
    "nop ; nop ; ldunifrf.rf10",
    "nop ; nop ; ldunifrf.rf18",
    "ldvpmv_in rf0,  0 ; nop",
    "ldvpmv_in rf1,  1 ; nop",
    "ldvpmv_in rf2,  2 ; nop",
    "ldvpmv_in rf11,  3 ; nop",
    "ldvpmv_in rf12,  4 ; nop",
    "ldvpmv_in rf14,  5 ; nop",
    "ldvpmv_in rf15,  6 ; nop",
    "ldvpmv_in rf16,  7 ; nop",
    "ldvpmv_in rf17,  8 ; nop",
    /* Skinning: the weights, and the palette indices in one word. */
    "ldvpmv_in rf19, 9 ; nop",
    "ldvpmv_in rf20, 10 ; nop",
    "ldvpmv_in rf21, 11 ; nop",
    "ldvpmv_in rf22, 12 ; nop",
    "ldvpmv_in rf23, 13 ; nop",
    "nop ; nop ; ldunifrf.rf27",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf25",
    /* S = c . w_in, then rf13 = S - 1 */
    "nop ; nop ; ldunifrf.rf4",
    "nop ; nop ; ldunifrf.rf5",
    "nop ; nop ; ldunifrf.rf6",
    "nop ; nop ; ldunifrf.rf7",
    "nop ; fmul r0, rf4, rf19",
    "nop ; fmul r1, rf5, rf20",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf21",
    "fadd r0, r0, r1 ; fmul r1, rf7, rf22",
    "fadd r0, r0, r1 ; nop",
    "fsub rf13, r0, 0x3f800000 ; nop",
    /* w_k = a_k w_in_k + b_k (1 - S) */
    "nop ; nop ; ldunifrf.rf4",
    "nop ; nop ; ldunifrf.rf5",
    "nop ; nop ; ldunifrf.rf6",
    "nop ; nop ; ldunifrf.rf7",
    "nop ; fmul rf19, rf19, rf4",
    "nop ; fmul rf20, rf20, rf5",
    "nop ; fmul rf21, rf21, rf6",
    "nop ; fmul rf22, rf22, rf7",
    "nop ; nop ; ldunif",
    "nop ; fmul r0, r5, rf13 ; ldunif",
    "fsub rf19, rf19, r0 ; fmul r0, r5, rf13 ; ldunif",
    "fsub rf20, rf20, r0 ; fmul r0, r5, rf13 ; ldunif",
    "fsub rf21, rf21, r0 ; fmul r0, r5, rf13",
    "fsub rf22, rf22, r0 ; nop",
    /* rf9 = 16, rf8 = 32 (row offsets), rf3 = 63 (the index mask) */
    "or rf9, 1, 1 ; nop",
    "shl rf9, rf9, 4 ; nop",
    "shl rf8, rf9, 1 ; nop",
    "or rf3, 15, 15 ; nop",
    "shl rf3, rf3, 2 ; nop",
    "or rf3, rf3, 3 ; nop",
    /* matrix k's address: base + (index k & 63) * 48, index k in bits
     * 8k-8k+7 of the word, the bytes the array lacks taken from the
     * current indices; a shift of -8 is 24 (the low five bits) */
    "and rf23, rf23, rf24 ; nop",
    "or rf23, rf23, rf25 ; nop",
    "shr r0, rf23, -8 ; nop",
    "and r0, r0, rf3 ; nop",
    "shl r1, r0, 5 ; nop",
    "shl r0, r0, 4 ; nop",
    "add r0, r0, r1 ; nop",
    "add rf26, r0, rf27 ; nop",
    "shr r0, rf23, rf9 ; nop",
    "and r0, r0, rf3 ; nop",
    "shl r1, r0, 5 ; nop",
    "shl r0, r0, 4 ; nop",
    "add r0, r0, r1 ; nop",
    "add rf25, r0, rf27 ; nop",
    "shr r0, rf23, 8 ; nop",
    "and r0, r0, rf3 ; nop",
    "shl r1, r0, 5 ; nop",
    "shl r0, r0, 4 ; nop",
    "add r0, r0, r1 ; nop",
    "add rf24, r0, rf27 ; nop",
    "and r0, rf23, rf3 ; nop",
    "shl r1, r0, 5 ; nop",
    "shl r0, r0, 4 ; nop",
    "add r0, r0, r1 ; nop",
    "add rf23, r0, rf27 ; nop",
    "sub rf28, rf28, rf28 ; nop",
    "sub rf29, rf29, rf29 ; nop",
    "sub rf30, rf30, rf30 ; nop",
    /* eye += w_k (row r . (x,y,z,1)), one 16-byte row at a time */
    "or tmuau, rf23, rf23 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf19",
    "fadd rf28, rf28, r0 ; nop",
    "add tmuau, rf23, rf9 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf19",
    "fadd rf29, rf29, r0 ; nop",
    "add tmuau, rf23, rf8 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf19",
    "fadd rf30, rf30, r0 ; nop",
    "or tmuau, rf24, rf24 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf20",
    "fadd rf28, rf28, r0 ; nop",
    "add tmuau, rf24, rf9 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf20",
    "fadd rf29, rf29, r0 ; nop",
    "add tmuau, rf24, rf8 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf20",
    "fadd rf30, rf30, r0 ; nop",
    "or tmuau, rf25, rf25 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf21",
    "fadd rf28, rf28, r0 ; nop",
    "add tmuau, rf25, rf9 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf21",
    "fadd rf29, rf29, r0 ; nop",
    "add tmuau, rf25, rf8 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf21",
    "fadd rf30, rf30, r0 ; nop",
    "or tmuau, rf26, rf26 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf22",
    "fadd rf28, rf28, r0 ; nop",
    "add tmuau, rf26, rf9 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf22",
    "fadd rf29, rf29, r0 ; nop",
    "add tmuau, rf26, rf8 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf22",
    "fadd rf30, rf30, r0 ; nop",
    /* w = sum of the weights; the eye position into rf0-rf3 */
    "fadd r0, rf19, rf20 ; nop",
    "fadd r0, r0, rf21 ; nop",
    "fadd rf3, r0, rf22 ; nop",
    "or rf0, rf28, rf28 ; nop",
    "or rf1, rf29, rf29 ; nop",
    "or rf2, rf30, rf30 ; nop",
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd recip, rf7, r0 ; nop",
    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf18",
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    "nop ; nop ; ldunifrf.rf0",
    "nop ; fmul rf13, rf13, rf0 ; ldunifrf.rf1",
    "fadd rf13, rf13, rf1 ; nop",
    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",
    "stvpmv 4, rf11 ; nop",
    "stvpmv 5, rf12 ; nop",
    "stvpmv 6, rf14 ; nop",
    "stvpmv 7, rf15 ; nop",
    "stvpmv 8, rf16 ; nop",
    "stvpmv 9, rf17 ; nop",
    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

static const char* g_coordinate_shader_skin_assembly[] =
{
    "nop ; nop ; ldunifrf.rf10",
    "nop ; nop ; ldunifrf.rf14",
    "ldvpmv_in rf0,  0 ; nop",
    "ldvpmv_in rf1,  1 ; nop",
    "ldvpmv_in rf2,  2 ; nop",
    /* Skinning: the weights, and the palette indices in one word. */
    "ldvpmv_in rf19, 3 ; nop",
    "ldvpmv_in rf20, 4 ; nop",
    "ldvpmv_in rf21, 5 ; nop",
    "ldvpmv_in rf22, 6 ; nop",
    "ldvpmv_in rf23, 7 ; nop",
    "nop ; nop ; ldunifrf.rf27",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf25",
    /* S = c . w_in, then rf13 = S - 1 */
    "nop ; nop ; ldunifrf.rf4",
    "nop ; nop ; ldunifrf.rf5",
    "nop ; nop ; ldunifrf.rf6",
    "nop ; nop ; ldunifrf.rf7",
    "nop ; fmul r0, rf4, rf19",
    "nop ; fmul r1, rf5, rf20",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf21",
    "fadd r0, r0, r1 ; fmul r1, rf7, rf22",
    "fadd r0, r0, r1 ; nop",
    "fsub rf13, r0, 0x3f800000 ; nop",
    /* w_k = a_k w_in_k + b_k (1 - S) */
    "nop ; nop ; ldunifrf.rf4",
    "nop ; nop ; ldunifrf.rf5",
    "nop ; nop ; ldunifrf.rf6",
    "nop ; nop ; ldunifrf.rf7",
    "nop ; fmul rf19, rf19, rf4",
    "nop ; fmul rf20, rf20, rf5",
    "nop ; fmul rf21, rf21, rf6",
    "nop ; fmul rf22, rf22, rf7",
    "nop ; nop ; ldunif",
    "nop ; fmul r0, r5, rf13 ; ldunif",
    "fsub rf19, rf19, r0 ; fmul r0, r5, rf13 ; ldunif",
    "fsub rf20, rf20, r0 ; fmul r0, r5, rf13 ; ldunif",
    "fsub rf21, rf21, r0 ; fmul r0, r5, rf13",
    "fsub rf22, rf22, r0 ; nop",
    /* rf9 = 16, rf8 = 32 (row offsets), rf3 = 63 (the index mask) */
    "or rf9, 1, 1 ; nop",
    "shl rf9, rf9, 4 ; nop",
    "shl rf8, rf9, 1 ; nop",
    "or rf3, 15, 15 ; nop",
    "shl rf3, rf3, 2 ; nop",
    "or rf3, rf3, 3 ; nop",
    /* matrix k's address: base + (index k & 63) * 48, index k in bits
     * 8k-8k+7 of the word, the bytes the array lacks taken from the
     * current indices; a shift of -8 is 24 (the low five bits) */
    "and rf23, rf23, rf24 ; nop",
    "or rf23, rf23, rf25 ; nop",
    "shr r0, rf23, -8 ; nop",
    "and r0, r0, rf3 ; nop",
    "shl r1, r0, 5 ; nop",
    "shl r0, r0, 4 ; nop",
    "add r0, r0, r1 ; nop",
    "add rf26, r0, rf27 ; nop",
    "shr r0, rf23, rf9 ; nop",
    "and r0, r0, rf3 ; nop",
    "shl r1, r0, 5 ; nop",
    "shl r0, r0, 4 ; nop",
    "add r0, r0, r1 ; nop",
    "add rf25, r0, rf27 ; nop",
    "shr r0, rf23, 8 ; nop",
    "and r0, r0, rf3 ; nop",
    "shl r1, r0, 5 ; nop",
    "shl r0, r0, 4 ; nop",
    "add r0, r0, r1 ; nop",
    "add rf24, r0, rf27 ; nop",
    "and r0, rf23, rf3 ; nop",
    "shl r1, r0, 5 ; nop",
    "shl r0, r0, 4 ; nop",
    "add r0, r0, r1 ; nop",
    "add rf23, r0, rf27 ; nop",
    "sub rf28, rf28, rf28 ; nop",
    "sub rf29, rf29, rf29 ; nop",
    "sub rf30, rf30, rf30 ; nop",
    /* eye += w_k (row r . (x,y,z,1)), one 16-byte row at a time */
    "or tmuau, rf23, rf23 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf19",
    "fadd rf28, rf28, r0 ; nop",
    "add tmuau, rf23, rf9 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf19",
    "fadd rf29, rf29, r0 ; nop",
    "add tmuau, rf23, rf8 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf19",
    "fadd rf30, rf30, r0 ; nop",
    "or tmuau, rf24, rf24 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf20",
    "fadd rf28, rf28, r0 ; nop",
    "add tmuau, rf24, rf9 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf20",
    "fadd rf29, rf29, r0 ; nop",
    "add tmuau, rf24, rf8 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf20",
    "fadd rf30, rf30, r0 ; nop",
    "or tmuau, rf25, rf25 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf21",
    "fadd rf28, rf28, r0 ; nop",
    "add tmuau, rf25, rf9 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf21",
    "fadd rf29, rf29, r0 ; nop",
    "add tmuau, rf25, rf8 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf21",
    "fadd rf30, rf30, r0 ; nop",
    "or tmuau, rf26, rf26 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf22",
    "fadd rf28, rf28, r0 ; nop",
    "add tmuau, rf26, rf9 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf22",
    "fadd rf29, rf29, r0 ; nop",
    "add tmuau, rf26, rf8 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf5",
    "nop ; nop ; ldtmu.rf6",
    "nop ; nop ; ldtmu.rf7",
    "nop ; fmul r0, rf4, rf0",
    "nop ; fmul r1, rf5, rf1",
    "fadd r0, r0, r1 ; fmul r1, rf6, rf2",
    "fadd r0, r0, r1 ; nop",
    "fadd r0, r0, rf7 ; nop",
    "nop ; fmul r0, r0, rf22",
    "fadd rf30, rf30, r0 ; nop",
    /* w = sum of the weights; the eye position into rf0-rf3 */
    "fadd r0, rf19, rf20 ; nop",
    "fadd r0, r0, rf21 ; nop",
    "fadd rf3, r0, rf22 ; nop",
    "or rf0, rf28, rf28 ; nop",
    "or rf1, rf29, rf29 ; nop",
    "or rf2, rf30, rf30 ; nop",
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf7, rf7, r0 ; nop",
    "or recip, rf7, rf7             ; nop",
    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf14",
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; nop",
    "stvpmv 0, rf4                  ; nop",
    "stvpmv 1, rf5                  ; nop",
    "stvpmv 2, rf6                  ; nop",
    "stvpmv 3, rf7                  ; nop",
    "stvpmv 4, rf8                  ; nop",
    "stvpmv 5, rf9                  ; nop",
    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/*
 * Combined (smooth+textured, GL_MODULATE) vertex shader for draws that
 * carry a real per-vertex w (draw.c's needs_real_w: any combined or
 * smooth_alphatest draw whose vertices have w != 1) -- a COPY of
 * g_vertex_shader_smooth_textured_assembly above. Two differences only:
 *   1. w_m read as a REAL 4th VPM input word (offset 3) instead of
 *      hardcoded 1.0, for the same reason as
 *      g_coordinate_shader_clipspace_assembly above.
 *   2. Every subsequent input's VPM offset shifted by +1 (s/t: 3,4 -> 4,5;
 *      color r/g/b/a: 5,6,7,8 -> 6,7,8,9) to make room for the real w_m at
 *      offset 3 -- position occupies offsets 0-3 (4 words), not 0-2.
 * The matrix-multiply core and every output slot are byte-for-byte
 * unchanged from the original.
 *
 * Input word count is 10 (4 position + 2 texcoord + 4 color), one more
 * than the original's 9 -- per MESA's own sizing formula
 * (align(word_count,8)/8, see the original shader's own comment),
 * ceil(10/8)=2 sectors, the same as ceil(9/8)=2, so
 * vertex_shader_input_vpm_segment_size is unchanged from that variant.
 * Output word count/layout is unchanged too (still 4 fixed + 6 varying),
 * so the output segment size is unaffected.
 */
static const char* g_vertex_shader_smooth_textured_clipspace_assembly[] =
{
    "ldvpmv_in rf3, 3 ; nop", // w_m -- REAL clip-space w, not hardcoded 1.0

    "nop ; nop ; ldunifrf.rf10", // scale_p

    "nop ; nop ; ldunifrf.rf18", // scale_p_y

    "ldvpmv_in rf0,  0 ; nop", // x_m
    "ldvpmv_in rf1,  1 ; nop", // y_m
    "ldvpmv_in rf2,  2 ; nop", // z_m

    "ldvpmv_in rf11,  4 ; nop", // s (shifted: offset 3 in the original)
    "ldvpmv_in rf12,  5 ; nop", // t (shifted: offset 4 in the original)
    "ldvpmv_in rf14,  6 ; nop", // color r (shifted: offset 5 in the original)
    "ldvpmv_in rf15,  7 ; nop", // color g (shifted: offset 6 in the original)
    "ldvpmv_in rf16,  8 ; nop", // color b (shifted: offset 7 in the original)
    "ldvpmv_in rf17,  9 ; nop", // color a (shifted: offset 8 in the original)

    /* Matrix multiply -- byte-for-byte identical to g_vertex_shader_smooth_textured_assembly. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd recip, rf7, r0 ; nop",

    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf18",
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values -- so these two reads must stay the LAST ldunif* in this
     * shader. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf0",          // viewport z scale  (context->sz)
    "nop ; fmul rf13, rf13, rf0 ; ldunifrf.rf1",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf1 ; nop",

    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",
    "stvpmv 4, rf11 ; nop", // s
    "stvpmv 5, rf12 ; nop", // t
    "stvpmv 6, rf14 ; nop", // color r
    "stvpmv 7, rf15 ; nop", // color g
    "stvpmv 8, rf16 ; nop", // color b
    "stvpmv 9, rf17 ; nop", // color a

    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/*
 * Multitexture -- vertex side. Same shape as
 * g_vertex_shader_smooth_textured_assembly just above (the established
 * "4 extra input words, 4 extra output varyings" pattern, copied rather
 * than re-derived): reads a SECOND texcoord pair (s1,t1, VPM input offsets
 * 5-6) alongside s0,t0 (3-4), using rf14/rf15 -- free/untouched by the
 * matrix-multiply core, the same registers the smooth-textured shader's
 * color passthrough uses for a different purpose. Passes all 4 straight
 * through unmodified (no color, no w needed -- MAX_TEXUNIT == 2 gives two
 * independent texcoord pairs, vertexbuffer.h). Input word count (3
 * position + 4 texcoord = 7) and output word count (4 position/w + 4
 * texcoord = 8) both fit within one 8-word VPM segment, so
 * vertex_shader_input/output_vpm_segment_size are 1 and 2 -- unlike
 * the smooth-textured shader's 9-word input, which needs an input size
 * of 2. The COORDINATE shader is reused unchanged
 * (COORDINATE_TEXTURED), on the same "never touches texcoord/color
 * varyings" reasoning as every other variant.
 */
static const char* g_vertex_shader_multitexture_assembly[] =
{
    "or rf3, 0x3f800000, 0x3f800000 ; nop", // w_m = 1.0

    "nop ; nop ; ldunifrf.rf10", // scale_p

    /* Separate Y-axis screen-space scale -- rf16, since rf14/15 are
     * already taken by s1/t1 in this variant. */
    "nop ; nop ; ldunifrf.rf16", // scale_p_y

    "ldvpmv_in rf0,  0 ; nop", // x_m
    "ldvpmv_in rf1,  1 ; nop", // y_m
    "ldvpmv_in rf2,  2 ; nop", // z_m

    "ldvpmv_in rf11,  3 ; nop", // s0
    "ldvpmv_in rf12,  4 ; nop", // t0
    "ldvpmv_in rf14,  5 ; nop", // s1
    "ldvpmv_in rf15,  6 ; nop", // t1

    /* Matrix multiply -- byte-for-byte identical to g_vertex_shader_assembly. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd recip, rf7, r0 ; nop",

    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf16", // scale_p_y, not the shared scale_p
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values -- so these two reads must stay the LAST ldunif* in this
     * shader. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf0",          // viewport z scale  (context->sz)
    "nop ; fmul rf13, rf13, rf0 ; ldunifrf.rf1",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf1 ; nop",

    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",
    "stvpmv 4, rf11 ; nop", // s0
    "stvpmv 5, rf12 ; nop", // t0
    "stvpmv 6, rf14 ; nop", // s1
    "stvpmv 7, rf15 ; nop", // t1

    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/*
 * Multitexture with the vertex colour -- vertex side. g_vertex_shader_
 * multitexture_assembly plus a colour passthrough: r,g,b,a from VPM input
 * words 7-10 (the third attribute record, after position and the two
 * texcoord pairs), written straight out as varyings 8-11 after
 * s0,t0,s1,t1 through rf4-rf7, which are free until the matrix multiply --
 * no register above rf16 is held. That is exactly the varying layout
 * g_fragment_shader_lit_multitexture_assembly reads (four texcoords,
 * then the colour), so the unlit multitextured draw that has a colour pairs
 * with that fragment shader unchanged: a fragment shader cannot tell how its
 * colour varyings were produced. 11 input words need two VPM input sectors
 * (draw.c sets vertex_shader_input_vpm_segment_size to 2 for this shape);
 * 12 output words fit the two output sectors every shape already uses.
 */
static const char* g_vertex_shader_multitexture_colour_assembly[] =
{
    "or rf3, 0x3f800000, 0x3f800000 ; nop", // w_m = 1.0

    "nop ; nop ; ldunifrf.rf10", // scale_p

    /* Separate Y-axis screen-space scale -- rf16, since rf14/15 are
     * already taken by s1/t1 in this variant. */
    "nop ; nop ; ldunifrf.rf16", // scale_p_y

    "ldvpmv_in rf0,  0 ; nop", // x_m
    "ldvpmv_in rf1,  1 ; nop", // y_m
    "ldvpmv_in rf2,  2 ; nop", // z_m

    "ldvpmv_in rf11,  3 ; nop", // s0
    "ldvpmv_in rf12,  4 ; nop", // t0
    "ldvpmv_in rf14,  5 ; nop", // s1
    "ldvpmv_in rf15,  6 ; nop", // t1
    /* EVERY INPUT IS READ BEFORE ANY OUTPUT IS WRITTEN. The input and output
     * VPM segments are shared (the record leaves the separate-blocks bit
     * clear), so output 9 is input 9's location: a write to it before input 9
     * is read can replace b with g. Mesa's rule, qpu_schedule.c: all reads of
     * a location before all writes. rf4-rf7 are free until the matrix multiply. */
    "ldvpmv_in rf4,  7 ; nop", // r
    "ldvpmv_in rf5,  8 ; nop", // g
    "ldvpmv_in rf6,  9 ; nop", // b
    "ldvpmv_in rf7, 10 ; nop", // a
    "stvpmv 8, rf4 ; nop",
    "stvpmv 9, rf5 ; nop",
    "stvpmv 10, rf6 ; nop",
    "stvpmv 11, rf7 ; nop",

    /* Matrix multiply -- byte-for-byte identical to g_vertex_shader_assembly. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd recip, rf7, r0 ; nop",

    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf16", // scale_p_y, not the shared scale_p
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values -- so these two reads must stay the LAST ldunif* in this
     * shader. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf0",          // viewport z scale  (context->sz)
    "nop ; fmul rf13, rf13, rf0 ; ldunifrf.rf1",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf1 ; nop",

    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",
    "stvpmv 4, rf11 ; nop", // s0
    "stvpmv 5, rf12 ; nop", // t0
    "stvpmv 6, rf14 ; nop", // s1
    "stvpmv 7, rf15 ; nop", // t1

    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/*
 * Multitexture -- fragment side. Two TMU fetches (one per texture unit) in
 * ONE fragment shader invocation; every other shader here does at most one
 * TMU round-trip.
 *
 * The sequencing follows MESA's compiler: `broadcom/compiler/nir_to_vir.c`'s
 * `vir_emit_thrsw()` (only a SINGLE, non-doubled `thrsw` per texture
 * operation -- the doubled "last thread switch" pair applies only to
 * whichever one turns out to be truly last) and `ntq_flush_tmu()` ("Emits
 * the thread switch and LDTMU/TMUWT for ALL OUTSTANDING TMU operations",
 * i.e. multiple queued texture requests are batched behind ONE thrsw wait
 * and the results read back with multiple sequential `LDTMU` calls in FIFO
 * issue order, not a wait-per-fetch pattern). Applied here: both fetches
 * are ISSUED back-to-back (unit 0's tmut/tmus trigger, then unit 1's) with
 * NO wait in between; only unit 1's trigger gets the doubled thrsw pair,
 * since it is the shader's only/last TMU-wait point; all 4 result words
 * (2 per fetch) are then read via 4 sequential `ldtmu` calls in the SAME
 * order the fetches were issued. That also satisfies this file's thrsw
 * protocol: 2 consecutive + >=3-instruction gap + one more thrsw at the
 * tlb write.
 *
 * s0/t0 reconstruction + unit-0 TMU config (2 `wrtmuc` calls, consuming
 * the first 2 fragment uniforms) is BYTE-FOR-BYTE the sequence from
 * g_fragment_shader_assembly, copied verbatim. s1/t1 reconstruction +
 * unit-1 TMU config (2 MORE `wrtmuc` calls, consuming 2 MORE fragment
 * uniforms appended after unit 0's in the same per-draw-call uniform
 * buffer) is the exact same sequence again, just with fresh scratch
 * registers (rf16/rf17 for s1/t1, unused anywhere else in this shader) and
 * a second, independent texture/sampler state -- draw.c must emit texture
 * state twice through `v3d_texture_emit_state`, once per bound unit, and
 * build two TMU config uniform pairs.
 *
 * GL_MODULATE multiplies all four channels, not just RGB (matching
 * `V3D_TEXENV_MODULATE`, the default `texenv_mode` every new texture object
 * gets, texture.c). Each texel word already holds two f16 channels, so one
 * `vfmul` multiplies a whole word pair and writes the packed result straight
 * to tlb: the four ldtmu words become two instructions, with no widening to
 * f32 and no scratch registers.
 */
static const char* g_fragment_shader_multitexture_assembly[] = {
    /* Unit 0: s0/t0 reconstruction + TMU config, byte-for-byte the same
     * sequence -- issues the fetch but does NOT wait yet. */
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "or tmus, rf6, rf6 ; nop", /* triggers unit 0's fetch, queued */

    /* Unit 1: s1/t1 reconstruction + TMU config -- same sequence again,
     * fresh registers. The doubled thrsw pair goes on THIS fetch's
     * trigger since it's the shader's last TMU-wait point. */
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf17, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "nop ; nop ; thrsw", /* last-thrsw signal, part 1 of 2 */
    "nop ; nop ; thrsw",                  /* last-thrsw signal, part 2 of 2 */
    "or tmus, rf17, rf17 ; nop",          /* triggers unit 1's fetch, queued */

    /* Read both fetches' results, FIFO issue order: unit 0 first, then
     * unit 1. */
    "nop ; nop ; ldtmu.rf4",  // unit0 blue_green
    "nop ; nop ; ldtmu.rf3",  // unit0 red_alpha
    "nop ; nop ; ldtmu.rf19", // unit1 blue_green
    "nop ; nop ; ldtmu.rf18", // unit1 red_alpha

    /* Combine: multiply all 4 channels (GL_MODULATE). */

    "nop ; vfmul tlb, rf4, rf19 ; thrsw", // final thread-end thrsw
    "nop ; vfmul tlb, rf3, rf18",
    "nop                   ; nop",
};

/*
 * GL_ALPHA_TEST (GL_GREATER), multitextured, no colour (a draw in white):
 * g_fragment_shader_multitexture_assembly with the threshold read and discard
 * on the final alpha, unit 0's times unit 1's, and the passthrough depth
 * write. Same uniforms as the colour variant: the two TMU config pairs, the
 * threshold (rf15), the TLB config word. A white draw under the alpha test
 * keeps four varyings and the colourless vertex shader.
 */
static const char* g_fragment_shader_multitexture_alphatest_greater_assembly[] = {
    /* Unit 0: s0/t0 reconstruction + TMU config, byte-for-byte the same
     * sequence -- issues the fetch but does NOT wait yet. */
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "or tmus, rf6, rf6 ; nop", /* triggers unit 0's fetch, queued */

    /* Unit 1: s1/t1 reconstruction + TMU config -- same sequence again,
     * fresh registers. The doubled thrsw pair goes on THIS fetch's
     * trigger since it's the shader's last TMU-wait point. */
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf17, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "nop ; nop ; thrsw", /* last-thrsw signal, part 1 of 2 */
    "nop ; nop ; thrsw",                  /* last-thrsw signal, part 2 of 2 */
    "or tmus, rf17, rf17 ; nop",          /* triggers unit 1's fetch, queued */

    /* Read both fetches' results, FIFO issue order: unit 0 first, then
     * unit 1. */
    "nop ; nop ; ldtmu.rf4",  // unit0 blue_green
    "nop ; nop ; ldtmu.rf3",  // unit0 red_alpha
    "nop ; nop ; ldtmu.rf19", // unit1 blue_green
    "nop ; nop ; ldtmu.rf18", // unit1 red_alpha

    /* Combine: multiply all 4 channels (GL_MODULATE). */

    "nop ; fmul rf10, rf3.h, rf18.h ; ldunifrf.rf15", // the final alpha (unit 0 x unit 1); the threshold
    "fcmp.pushc -, rf10, rf15 ; nop", // IFA true means threshold >= alpha (alpha <= threshold)
    "setmsf.ifa -, 0 ; nop",          // discard when alpha <= threshold
    "or tlbu, rf10, rf10 ; nop",      // passthrough Z write; consumes the TLB config word
    "nop ; vfmul tlb, rf4, rf19 ; thrsw", // final thread-end thrsw
    "nop ; vfmul tlb, rf3, rf18",
    "nop                   ; nop",
};

/*
 * LIT, MULTITEXTURED, GL_MODULATE on unit 1. The unlit variant computes
 * texel0 x texel1 and reads no colour at all; this one reads the lit colour as
 * four varyings and multiplies it in, which is GL's rule -- unit 0 modulates
 * its texel with the PRIMARY colour, and under lighting that colour is the lit
 * one.
 *
 * GL_REPLACE needs no lit variant: texel1 replaces everything, so the primary
 * colour is correctly dropped, and that shader reads only the four texcoord
 * varyings with the colour sitting after them unread -- so it pairs with the
 * lit vertex shader as it is.
 */
static const char* g_fragment_shader_lit_multitexture_assembly[] = {
    /* Unit 0: s0/t0 reconstruction + TMU config, byte-for-byte the same
     * sequence -- issues the fetch but does NOT wait yet. */
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "or tmus, rf6, rf6 ; nop", /* triggers unit 0's fetch, queued */

    /* Unit 1: s1/t1 reconstruction + TMU config -- same sequence again,
     * fresh registers. The doubled thrsw pair goes on THIS fetch's
     * trigger since it's the shader's last TMU-wait point. */
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf17, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    /* THE LIT COLOUR, four varyings. ldvary is sequential and the
     * vertex shader emits the colour after both texcoord pairs, so
     * these follow on. Read here, with the other varying reads and
     * before the last-thrsw pair. */
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf24, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf25, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf26, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf27, r1, r5 ; nop",
    "nop ; nop",
    "nop ; nop ; thrsw", /* last-thrsw signal, part 1 of 2 */
    "nop ; nop ; thrsw",                  /* last-thrsw signal, part 2 of 2 */
    "or tmus, rf17, rf17 ; nop",          /* triggers unit 1's fetch, queued */

    /* Read both fetches' results, FIFO issue order: unit 0 first, then
     * unit 1. */
    "nop ; nop ; ldtmu.rf4",  // unit0 blue_green
    "nop ; nop ; ldtmu.rf3",  // unit0 red_alpha
    "nop ; nop ; ldtmu.rf19", // unit1 blue_green
    "nop ; fmul r0, rf4.l, rf19.l ; ldtmu.rf18", // unit1 red_alpha

    /* Combine: multiply all 4 channels (GL_MODULATE). */
    "nop ; fmul rf7, r0, rf24",
    "nop ; fmul r0, rf4.h, rf19.h",
    "nop ; fmul rf8, r0, rf25",
    "nop ; fmul r0, rf3.l, rf18.l",
    "nop ; fmul rf9, r0, rf26",
    "nop ; fmul r0, rf3.h, rf18.h",
    "nop ; fmul rf10, r0, rf27",

    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * GL_ALPHA_TEST (GL_GREATER), multitextured, with the vertex colour.
 * g_fragment_shader_lit_multitexture_assembly verbatim up to the final
 * multiply (texel0 x texel1 x colour, rf7-rf10 = blue/green/red/alpha), then
 * the GL_GREATER discard of g_fragment_shader_textured_smooth_alphatest_
 * greater_assembly on the FINAL alpha, as GL tests the fragment's alpha after
 * texturing. Uniforms: the two units' TMU config pairs (the four wrtmuc), the
 * threshold (rf15, free in this shader), then the TLB config word the tlbu
 * write consumes -- the order draw.c writes them in.
 */
static const char* g_fragment_shader_multitexture_colour_alphatest_greater_assembly[] = {
    /* Unit 0: s0/t0 reconstruction + TMU config, byte-for-byte the same
     * sequence -- issues the fetch but does NOT wait yet. */
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "or tmus, rf6, rf6 ; nop", /* triggers unit 0's fetch, queued */

    /* Unit 1: s1/t1 reconstruction + TMU config -- same sequence again,
     * fresh registers. The doubled thrsw pair goes on THIS fetch's
     * trigger since it's the shader's last TMU-wait point. */
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf17, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    /* THE LIT COLOUR, four varyings. ldvary is sequential and the
     * vertex shader emits the colour after both texcoord pairs, so
     * these follow on. Read here, with the other varying reads and
     * before the last-thrsw pair. */
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf24, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf25, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf26, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf27, r1, r5 ; nop",
    "nop ; nop",
    "nop ; nop ; thrsw", /* last-thrsw signal, part 1 of 2 */
    "nop ; nop ; thrsw",                  /* last-thrsw signal, part 2 of 2 */
    "or tmus, rf17, rf17 ; nop",          /* triggers unit 1's fetch, queued */

    /* Read both fetches' results, FIFO issue order: unit 0 first, then
     * unit 1. */
    "nop ; nop ; ldtmu.rf4",  // unit0 blue_green
    "nop ; nop ; ldtmu.rf3",  // unit0 red_alpha
    "nop ; nop ; ldtmu.rf19", // unit1 blue_green
    "nop ; fmul r0, rf4.l, rf19.l ; ldtmu.rf18", // unit1 red_alpha

    /* Combine: multiply all 4 channels (GL_MODULATE). */
    "nop ; fmul rf7, r0, rf24",
    "nop ; fmul r0, rf4.h, rf19.h",
    "nop ; fmul rf8, r0, rf25",
    "nop ; fmul r0, rf3.l, rf18.l",
    "nop ; fmul rf9, r0, rf26",
    "nop ; fmul r0, rf3.h, rf18.h",
    "nop ; fmul rf10, r0, rf27 ; ldunifrf.rf15", // alpha; the threshold

    "fcmp.pushc -, rf10, rf15 ; nop", // IFA true means threshold >= alpha (alpha <= threshold)
    "setmsf.ifa -, 0 ; nop",          // discard when alpha <= threshold; keep when alpha > threshold

    /* Passthrough Z write, as in every alpha-test shader: after the
     * discard and before the colour vfpacks. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends after the threshold. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};


/*
 * GL_DECAL for multitexture. Byte-for-byte identical fetch/unpack section
 * to g_fragment_shader_multitexture_assembly above (copied, not
 * re-derived). Only the "Combine" step differs -- GL_DECAL semantics for
 * 2-stage texturing: stage1 (unit 1) decals onto stage0's result (unit 0
 * alone, since the multitexture vertex shader has no per-vertex color
 * input to serve as a "previous stage" seed -- see its own comment):
 * result.rgb = LERP(unit0.rgb, unit1.rgb, unit1.alpha), result.a =
 * unit0.alpha unchanged (GL_DECAL preserves the incoming alpha and only
 * replaces colour). The LERP uses the standard a+t*(b-a) identity. rf10
 * (alpha) is deliberately left untouched by this block, so the shared
 * output section still reads a correct value.
 */
static const char* g_fragment_shader_multitexture_decal_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "or tmus, rf6, rf6 ; nop",

    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf17, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf17, rf17 ; nop",

    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf3",
    "nop ; nop ; ldtmu.rf19",
    "nop ; fmov rf7, rf4.l ; ldtmu.rf18",

    "nop ; fmov rf8, rf4.h",
    "nop ; fmov rf9, rf3.l",


    /* Combine: GL_DECAL -- result.rgb = unit0 + unit1.alpha*(unit1-unit0), result.a = unit0.alpha (rf10, untouched). */
    "fsub r0, rf19.l, rf7 ; nop",  // r0 = unit1_blue - unit0_blue
    "nop ; fmul r0, r0, rf18.h",    // r0 *= unit1_alpha
    "fadd rf7, rf7, r0 ; nop",    // rf7 = result_blue

    "fsub r0, rf19.h, rf8 ; nop",
    "nop ; fmul r0, r0, rf18.h",
    "fadd rf8, rf8, r0 ; nop",

    "fsub r0, rf18.l, rf9 ; nop",
    "nop ; fmul r0, r0, rf18.h",
    "fadd rf9, rf9, r0 ; nop",

    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf3.h ; nop",
    "nop                   ; nop",
};

/*
 * GL_REPLACE for multitexture -- stage1 (unit 1) discards stage0's result
 * entirely and outputs unit 1's own texel unchanged (GL_REPLACE semantics:
 * "texture replaces the incoming fragment", no dependence on unit 0 at
 * all). Unit 0's fetch still happens -- draw.c configures both TMUs
 * identically regardless of env mode, which avoids per-variant CPU-side
 * branching -- but its result is never read past the unpack step: the
 * "Combine" step here is a plain register copy (`or rfX, rfY, rfY`, this
 * file's copy/passthrough idiom) from unit 1's unpacked texel (rf20-23)
 * into rf7-10, so the SAME shared output section below works unchanged
 * whichever combine mode ran.
 */
static const char* g_fragment_shader_multitexture_replace_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "or tmus, rf6, rf6 ; nop",

    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf17, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf17, rf17 ; nop",

    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf3",
    "nop ; nop ; ldtmu.rf19",
    "nop ; fmov rf8, rf4.h ; ldtmu.rf18",

    "nop ; fmov rf10, rf3.h",

    "nop ; fmov rf20, rf19.l",
    "nop ; fmov rf21, rf19.h",
    "nop ; fmov rf22, rf18.l",
    "nop ; fmov rf23, rf18.h",

    /* Combine: GL_REPLACE -- unit 0's texel (rf7-10) is discarded, replaced with unit 1's (rf20-23). */
    "or rf7, rf20, rf20 ; nop",
    "or rf8, rf21, rf21 ; nop",
    "or rf9, rf22, rf22 ; nop",
    "or rf10, rf23, rf23 ; nop",

    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * GL_ADD for multitexture (EXT_texture_env_add on unit 1): Cv = C0 + C1,
 * Av = A0 * A1, GL 1.3's ADD with unit 0's result as the previous stage --
 * the same arithmetic as the unit-0 envadd shader, on the two texels this
 * shader family fetches. Fetch section byte-for-byte the multitexture
 * shader's; only the combine differs. The colour sums are clamped to 1.0 (ADD
 * is the one mode that can exceed it); rf20 holds the 1.0, a unit-1 scratch
 * register the decal/replace variants use the same way.
 */
static const char* g_fragment_shader_multitexture_add_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "or tmus, rf6, rf6 ; nop",

    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf17, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf17, rf17 ; nop",

    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf3",
    "nop ; nop ; ldtmu.rf19",
    "or rf20, 0x3f800000, 0x3f800000 ; nop ; ldtmu.rf18",

    /* Combine: GL_ADD -- colour channels added and clamped, alpha multiplied. */
    "fadd rf7, rf4.l, rf19.l ; nop",
    "fadd rf8, rf4.h, rf19.h ; nop",
    "fadd rf9, rf3.l, rf18.l ; nop",
    "nop ; fmul rf10, rf3.h, rf18.h",
    "fmin rf7, rf7, rf20 ; nop",
    "fmin rf8, rf8, rf20 ; nop",
    "fmin rf9, rf9, rf20 ; nop",

    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * Fragment side of combined GL_MODULATE. The S/T-reconstruction-and-TMU-
 * fetch section (up through the two `ldtmu` loads) is BYTE-FOR-BYTE the
 * sequence from g_fragment_shader_assembly, copied rather than re-derived.
 * The only insertion is 4 sequential color-varying reads (r,g,b,a, in
 * g_fragment_shader_untextured_smooth_assembly's non-pipelined style,
 * registers rf20/rf21/rf22/rf23, unused by the surrounding code) placed
 * after the two `ldtmu` loads rather than before the TMU write -- see the
 * block's own note at that point for why the texel registers must already
 * be loaded. The final unpack step is a MULTIPLY of each texel
 * component by the matching vertex-color component rather than the base
 * shader's clear-then-add passthrough (blue*vB, green*vG, red*vR,
 * alpha*vA -- channel order matches that shader's texture-channel-swap
 * convention, `rf4.l`/`rf4.h` = blue/green, `rf3.l`/`rf3.h` = red/alpha).
 *
 * Thrsw gap: consecutive pair at instruction 19, final thread-end thrsw at
 * instruction 28 -- a gap of 9, well over the required >=3.
 */
static const char* g_fragment_shader_textured_smooth_assembly[] = {
    /* [unchanged from g_fragment_shader_assembly] S/T reconstruction. */
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",

    /* [unchanged] wait, write T/S into TMU, thrsw pair, ldtmu x2. */
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    /* Color-varying reads happen here, after ldtmu rather than before;
     * the position is inert either way.
     *
     * The 6 floats per vertex this shader consumes (s,t,r,g,b,a) cannot be
     * declared as ONE attribute record: the hardware's vec_size field is
     * only 2 bits, so 4 components is the absolute maximum a single
     * attribute record can represent. draw.c therefore splits them into
     * two records, 4 + 2 components (see its glShaderStateAttributeRecord
     * call site and v3d_vertex.h). */
    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red

    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green

    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue

    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha

    /* modulate: texel component * vertex-color component. The CPU side
     * (draw.c's texbuf/texbuf2 population) swaps which value (b vs r) it
     * writes into which buffer slot, to compensate for a cross-wiring
     * between the two split attribute records -- see draw.c's own comment
     * on that swap -- so rf20/rf21/rf22/rf23 hold true vertex
     * red/green/blue/alpha here. */
    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    "nop ; fmul rf10, rf3.h, rf23", // ch3 = texel ch3 * vertex alpha (TLB slot 3)

    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * TEXTURED, SMOOTH, with the secondary colour (GL_EXT_separate_specular_color):
 * textured_smooth, then three more varyings added after the modulate. Paired
 * with VERTEX_LIT_TEXTURED_SEPSPEC only.
 */
static const char* g_fragment_shader_textured_smooth_sepspec_assembly[] = {
    /* [unchanged from g_fragment_shader_assembly] S/T reconstruction. */
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",

    /* [unchanged] wait, write T/S into TMU, thrsw pair, ldtmu x2. */
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    /* Color-varying reads happen here, after ldtmu rather than before;
     * the position is inert either way.
     *
     * The 6 floats per vertex this shader consumes (s,t,r,g,b,a) cannot be
     * declared as ONE attribute record: the hardware's vec_size field is
     * only 2 bits, so 4 components is the absolute maximum a single
     * attribute record can represent. draw.c therefore splits them into
     * two records, 4 + 2 components (see its glShaderStateAttributeRecord
     * call site and v3d_vertex.h). */
    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red

    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green

    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue

    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha

    /* modulate: texel component * vertex-color component. The CPU side
     * (draw.c's texbuf/texbuf2 population) swaps which value (b vs r) it
     * writes into which buffer slot, to compensate for a cross-wiring
     * between the two split attribute records -- see draw.c's own comment
     * on that swap -- so rf20/rf21/rf22/rf23 hold true vertex
     * red/green/blue/alpha here. */
    /* THE SECONDARY COLOUR, outputs 10-12 of VERTEX_LIT_TEXTURED_SEPSPEC:
     * three more varyings, read as the four above, their channels paired
     * with rf20-rf22 so each lands on the same TLB slot. rf5/rf6 held S and
     * T, dead since the TMU write; only low registers, as the other
     * fragment shaders keep to. The two modulates left over ride along. */
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; fmul rf9, rf3.l, rf22",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf6, r1, r5 ; fmul rf10, rf3.h, rf23",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf11, r1, r5 ; nop",

    /* The colour sum, after the texture, clamped to [0,1] as GL clamps it.
     * The alpha takes no secondary. */
    "fadd rf7, rf7, rf5 ; nop",
    "fadd rf8, rf8, rf6 ; nop",
    "fadd rf9, rf9, rf11 ; nop",
    "fmin rf7, rf7, 0x3f800000 ; nop",
    "fmin rf8, rf8, 0x3f800000 ; nop",
    "fmin rf9, rf9, 0x3f800000 ; nop",

    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * TEXTURED, SMOOTH, GL_BLEND. Derived from textured_smooth.
 * rf7/rf8/rf9/rf10 are red/green/blue/alpha: uniform 0 is fixed_color's byte 0,
 * which is red, and it multiplies rf7.
 */
static const char* g_fragment_shader_textured_smooth_envblend_assembly[] = {
    /* [unchanged from g_fragment_shader_assembly] S/T reconstruction. */
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",

    /* [unchanged] wait, write T/S into TMU, thrsw pair, ldtmu x2. */
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    /* Color-varying reads happen here, after ldtmu rather than before;
     * the position is inert either way.
     *
     * The 6 floats per vertex this shader consumes (s,t,r,g,b,a) cannot be
     * declared as ONE attribute record: the hardware's vec_size field is
     * only 2 bits, so 4 components is the absolute maximum a single
     * attribute record can represent. draw.c therefore splits them into
     * two records, 4 + 2 components (see its glShaderStateAttributeRecord
     * call site and v3d_vertex.h). */
    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red

    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green

    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; nop", // rf22 = true vertex blue

    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; nop", // rf23 = true vertex alpha

    /* modulate: texel component * vertex-color component. The CPU side
     * (draw.c's texbuf/texbuf2 population) swaps which value (b vs r) it
     * writes into which buffer slot, to compensate for a cross-wiring
     * between the two split attribute records -- see draw.c's own comment
     * on that swap -- so rf20/rf21/rf22/rf23 hold true vertex
     * red/green/blue/alpha here. */
    /* GL_BLEND: Cv = Cp + Cs*(Cc - Cp). The primary colour is already in
     * rf20..rf23 from the varyings; the three environment-colour words are
     * this shader's ONLY uniforms past the two TMU config words. */
    "nop ; nop ; ldunifrf.rf13",
    "nop ; nop ; ldunifrf.rf14",
    "nop ; nop ; ldunifrf.rf15",
    "fsub rf13, rf13, rf20 ; nop",
    "fsub rf14, rf14, rf21 ; nop",
    "fsub rf15, rf15, rf22 ; nop",
    "nop ; fmul r0, rf4.l, rf13",
    "nop ; fmul r1, rf4.h, rf14",
    "nop ; fmul r2, rf3.l, rf15",
    "fadd rf7, rf20, r0 ; nop",
    "fadd rf8, rf21, r1 ; nop",
    "fadd rf9, rf22, r2 ; nop",
    "nop ; fmul rf10, rf3.h, rf23",

    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};


/*
 * TEXTURED, SMOOTH, GL_ADD. Derived from textured_smooth.
 * rf7/rf8/rf9/rf10 are red/green/blue/alpha: uniform 0 is fixed_color's byte 0,
 * which is red, and it multiplies rf7.
 */
static const char* g_fragment_shader_textured_smooth_envadd_assembly[] = {
    /* [unchanged from g_fragment_shader_assembly] S/T reconstruction. */
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",

    /* [unchanged] wait, write T/S into TMU, thrsw pair, ldtmu x2. */
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    /* Color-varying reads happen here, after ldtmu rather than before;
     * the position is inert either way.
     *
     * The 6 floats per vertex this shader consumes (s,t,r,g,b,a) cannot be
     * declared as ONE attribute record: the hardware's vec_size field is
     * only 2 bits, so 4 components is the absolute maximum a single
     * attribute record can represent. draw.c therefore splits them into
     * two records, 4 + 2 components (see its glShaderStateAttributeRecord
     * call site and v3d_vertex.h). */
    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red

    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green

    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; nop", // rf22 = true vertex blue

    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; nop", // rf23 = true vertex alpha

    /* modulate: texel component * vertex-color component. The CPU side
     * (draw.c's texbuf/texbuf2 population) swaps which value (b vs r) it
     * writes into which buffer slot, to compensate for a cross-wiring
     * between the two split attribute records -- see draw.c's own comment
     * on that swap -- so rf20/rf21/rf22/rf23 hold true vertex
     * red/green/blue/alpha here. */
    /* GL_ADD: Cv = Cp + Cs, Av = Ap * As. The combine stands apart from the
     * varying reads above rather than packing into them: each channel's
     * combine needs the ADD alu, which those instructions' fadds already
     * occupy. */
    "or rf11, 0x3f800000, 0x3f800000 ; nop",
    "fadd rf7, rf20, rf4.l ; nop",
    "fadd rf8, rf21, rf4.h ; nop",
    "fadd rf9, rf22, rf3.l ; nop",
    "nop ; fmul rf10, rf3.h, rf23",
    "fmin rf7, rf7, rf11 ; nop",
    "fmin rf8, rf8, rf11 ; nop",
    "fmin rf9, rf9, rf11 ; nop",

    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * TEXTURED, SMOOTH, GL_DECAL (a texture with alpha): the envadd shader above
 * with the DECAL combine -- see the flat one.
 */
static const char* g_fragment_shader_textured_smooth_envdecal_assembly[] = {
    /* [unchanged from g_fragment_shader_assembly] S/T reconstruction. */
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",

    /* [unchanged] wait, write T/S into TMU, thrsw pair, ldtmu x2. */
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    /* Color-varying reads happen here, after ldtmu rather than before;
     * the position is inert either way.
     *
     * The 6 floats per vertex this shader consumes (s,t,r,g,b,a) cannot be
     * declared as ONE attribute record: the hardware's vec_size field is
     * only 2 bits, so 4 components is the absolute maximum a single
     * attribute record can represent. draw.c therefore splits them into
     * two records, 4 + 2 components (see its glShaderStateAttributeRecord
     * call site and v3d_vertex.h). */
    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red

    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green

    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; nop", // rf22 = true vertex blue

    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; nop", // rf23 = true vertex alpha

    /* modulate: texel component * vertex-color component. The CPU side
     * (draw.c's texbuf/texbuf2 population) swaps which value (b vs r) it
     * writes into which buffer slot, to compensate for a cross-wiring
     * between the two split attribute records -- see draw.c's own comment
     * on that swap -- so rf20/rf21/rf22/rf23 hold true vertex
     * red/green/blue/alpha here. */
    /* GL_DECAL (a texture with alpha): Cv = Cp + At * (Ct - Cp), Av = Ap. */
    "fsub r0, rf4.l, rf20 ; nop",
    "nop ; fmul r0, r0, rf3.h",
    "fadd rf7, rf20, r0 ; nop",
    "fsub r0, rf4.h, rf21 ; nop",
    "nop ; fmul r0, r0, rf3.h",
    "fadd rf8, rf21, r0 ; nop",
    "fsub r0, rf3.l, rf22 ; nop",
    "nop ; fmul r0, r0, rf3.h",
    "fadd rf9, rf22, r0 ; nop",

    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf23 ; nop",
    "nop                   ; nop",
};


/*
 * GL_FOG, textured. Takes VERTEX_TEXTURED/COORDINATE_TEXTURED unchanged
 * (no color varying needed, same as plain FRAGMENT_TEXTURED) -- only the
 * fragment shader is its own, combining the texture-fetch sequence (s/t
 * reconstruction + TMU fetch + the sub/fadd unpack, byte-for-byte copies
 * of g_fragment_shader_assembly's lines, as the combined shader above also
 * reuses them) with the same uniform-driven fog-blend math as the
 * untextured fog shader.
 *
 * No extra thrsw pair is needed: the TMU fetch's own embedded pair ("or
 * tmut,...;thrsw" then "nop;nop;thrsw") already satisfies the mandatory
 * last-thread-switch signal, exactly as in the base texture shader and the
 * combined shader -- the fog-blend instructions here just extend that gap
 * before the final thrsw at the tlb write.
 *
 * The fog uniforms are read via ldunifrf AFTER the 2 TMU-config uniforms
 * consumed via wrtmuc during the texture-fetch sequence; draw.c appends
 * them to the same per-draw-call fragment uniform buffer, in that order.
 * The colour-modulation block below sits between the two -- see its own
 * comment for the full stream layout.
 */
static const char* g_fragment_shader_textured_fog_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    /* COLOUR MODULATION, FUSED WITH THE UNPACK. Eight instructions, not
     * sixteen: the fmul takes the unpack modifier on its own source, so zeroing
     * rf7-rf10 and widening the texel halves into them beforehand buys nothing
     * -- g_fragment_shader_textured_smooth_assembly already modulates this way.
     * Same four uniforms in the same order, read into rf20-rf23, which are dead
     * in this shader.
     *
     * Placed BEFORE the fog block for two independent reasons: draw.c writes
     * the colour words ahead of the fog words, so the read order must match;
     * and GL applies fog to the post-texture-environment colour, not to the
     * raw texel. Fog rewrites rf7-rf9 only, so the alpha modulated here
     * reaches the blend unit unchanged.
     *
     * The stream for this family is
     *   [TMU][TMU][r][g][b][a][U0][U1][U2][fog A][fog B][fog C][fog D][fog M][fog r][fog g]
     *   [fog b]  (+ [alpha_ref][TLB cfg] for the alphatest variants) */
    "nop ; nop ; ldunifrf.rf20",
    "nop ; nop ; ldunifrf.rf21",
    "nop ; nop ; ldunifrf.rf22",
    "nop ; fmul rf7, rf4.l, rf20 ; ldunifrf.rf23",
    "nop ; fmul rf8, rf4.h, rf21",  // rf8  = green * glColor
    "nop ; fmul rf9, rf3.l, rf22",  // rf9  = red   * glColor
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf11", // rf10 = alpha * glColor

    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop",

    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * GL_ALPHA_TEST (GL_GEQUAL), textured. Same reuse pattern as the textured
 * fog shader above: texture-fetch sequence + unpack, verbatim, then the
 * same uniform-driven alpha-discard mechanism as the untextured alphatest
 * shader. No extra thrsw pair needed, same reasoning as the fog variant.
 */
static const char* g_fragment_shader_textured_alphatest_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)


    /* COLOUR MODULATION. Without this block the shader would emit the texel
     * UNMODULATED and ignore glColor entirely -- and, with GL_MODULATE, hand
     * the hardware blend unit the texel's own alpha instead of glColor's, so
     * a translucent alpha-tested draw would render opaque (SRC_ALPHA
     * blending with 1.0 is a no-op).
     *
     * Every sibling shape does the same: the SMOOTH alphatest variants via
     * interpolated varyings (fmul rf10, rf3.h, rf23), the UNTEXTURED alphatest
     * variants via these same 4 uniforms, and FRAGMENT_TEXTURED_COLORMOD --
     * the plain textured+flat fallback -- via these same 4 uniforms in this
     * same order.
     *
     * UNIFORM STREAM for these shaders:
     *   [TMU][TMU][red][green][blue][alpha][alpha_ref][TLB cfg]
     * The two wrtmuc take words 0-1, these four ldunifrf take 2-5, rf15 takes 6,
     * and the `or tlbu` below implicitly takes word 7 -- exactly where draw.c
     * appends 0xffffff84. All seven variants of this family must carry this
     * block or they would read alpha_ref from the wrong word, desynchronising
     * the stream.
     *
     * rf5 is dead after the TMU request section above.
     * Channel order follows draw.c: its red word multiplies rf7 and its blue
     * word multiplies rf9, matching the texture sample's hardware channel
     * layout rather than fixed_color's logical order, which is why rf7 is
     * labelled blue above. */
    "nop ; nop ; ldunifrf.rf5",   // colour word 0 -> rf7
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf10, rf3.h, rf5 ; ldunifrf.rf15",

    "fcmp.pushc -, rf15, rf10 ; nop",
    "setmsf.ifna -, 0 ; nop",

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * GL_GREATER alpha test, textured. Same reuse pattern as the textured
 * GEQUAL shader above: texture-fetch sequence + unpack, verbatim, then the
 * untextured GREATER variant's fcmp-operand-swap/setmsf-condition-flip
 * discard mechanism (see that shader's own comment for the derivation)
 * instead of the GEQUAL pair's.
 */
static const char* g_fragment_shader_textured_alphatest_greater_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)


    /* colour modulation: see g_fragment_shader_textured_alphatest_assembly */
    "nop ; nop ; ldunifrf.rf5",
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf10, rf3.h, rf5 ; ldunifrf.rf15",

    "fcmp.pushc -, rf10, rf15 ; nop", // IFA true means threshold >= alpha (alpha <= threshold)
    "setmsf.ifa -, 0 ; nop",          // discard when alpha <= threshold; keep when alpha > threshold

    /* Passthrough Z write -- textured shape. Same mechanism, placement and
     * rationale as the untextured GREATER variant; see that shader for the
     * full derivation. The uniform stream here is the one
     * g_fragment_shader_textured_alphatest_assembly documents, so the tlbu
     * read lands on the TLB config word draw.c appends last. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config word from the uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * REMAINING alpha_func VARIANTS, textured. Same five discard blocks as the
 * untextured family above -- see that family's header comment for the full
 * fcmp/setmsf and fcmp.pushz derivation -- spliced onto this shape's own
 * texture-fetch + unpack preamble, copied verbatim from
 * g_fragment_shader_textured_alphatest_greater_assembly. Only the two/one
 * discard instructions differ between these five.
 */

/* GL_LESS, textured. */
static const char* g_fragment_shader_textured_alphatest_less_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)


    /* colour modulation: see g_fragment_shader_textured_alphatest_assembly */
    "nop ; nop ; ldunifrf.rf5",
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf10, rf3.h, rf5 ; ldunifrf.rf15",

    "fcmp.pushc -, rf15, rf10 ; nop", // IFA true means alpha >= threshold
    "setmsf.ifa -, 0 ; nop",          // discard when alpha >= threshold; keep when alpha < threshold

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* GL_LEQUAL, textured. */
static const char* g_fragment_shader_textured_alphatest_lequal_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)


    /* colour modulation: see g_fragment_shader_textured_alphatest_assembly */
    "nop ; nop ; ldunifrf.rf5",
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf10, rf3.h, rf5 ; ldunifrf.rf15",

    "fcmp.pushc -, rf10, rf15 ; nop", // IFA true means alpha <= threshold
    "setmsf.ifna -, 0 ; nop",         // discard when alpha > threshold; keep when alpha <= threshold

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* GL_EQUAL, textured. */
static const char* g_fragment_shader_textured_alphatest_equal_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)


    /* colour modulation: see g_fragment_shader_textured_alphatest_assembly */
    "nop ; nop ; ldunifrf.rf5",
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf10, rf3.h, rf5 ; ldunifrf.rf15",

    "fcmp.pushz -, rf15, rf10 ; nop", // Z flag: IFA true means alpha == threshold
    "setmsf.ifna -, 0 ; nop",         // discard when alpha != threshold

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* GL_NOTEQUAL, textured. */
static const char* g_fragment_shader_textured_alphatest_notequal_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)


    /* colour modulation: see g_fragment_shader_textured_alphatest_assembly */
    "nop ; nop ; ldunifrf.rf5",
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf10, rf3.h, rf5 ; ldunifrf.rf15",

    "fcmp.pushz -, rf15, rf10 ; nop", // Z flag: IFA true means alpha == threshold
    "setmsf.ifa -, 0 ; nop",          // discard when alpha == threshold

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* GL_NEVER, textured. Unconditional discard; the ldunifrf.rf15 is kept
 * unread on purpose -- see the untextured family's header comment. */
static const char* g_fragment_shader_textured_alphatest_never_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)


    /* colour modulation: see g_fragment_shader_textured_alphatest_assembly.
     * Kept even here, where every fragment is discarded, because the uniform
     * stream layout must be identical across all seven variants of this family
     * -- draw.c writes these four words for the whole class. */
    "nop ; nop ; ldunifrf.rf5",
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf10, rf3.h, rf5 ; ldunifrf.rf15",

    "setmsf -, 0 ; nop",         // discard every fragment, unconditionally

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * GL_ALPHA_TEST (GL_GREATER), textured + smooth.
 *
 * g_fragment_shader_textured_smooth_assembly's GL_MODULATE sequence
 * (texture fetch + per-vertex-color reads + final multiply, producing
 * rf7/rf8/rf9/rf10 = blue/green/red/alpha) verbatim, up through the
 * modulate step, with g_fragment_shader_textured_alphatest_greater_
 * assembly's own GL_GREATER discard block (ldunifrf threshold, fcmp/
 * setmsf) spliced in on the FINAL (post-modulation) alpha, before the
 * vfpack/thrsw -- matching GL semantics, where alpha test applies to the
 * fragment's final alpha and not the raw texel alpha.
 */
static const char* g_fragment_shader_textured_smooth_alphatest_greater_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",

    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red

    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green

    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue

    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha

    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf15", // ch3 = texel ch3 * vertex alpha (TLB slot 3)

    "fcmp.pushc -, rf10, rf15 ; nop", // IFA true means threshold >= alpha (alpha <= threshold)
    "setmsf.ifa -, 0 ; nop",          // discard when alpha <= threshold; keep when alpha > threshold

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * GL_ALPHA_TEST (GL_GEQUAL), textured + smooth. Identical to
 * g_fragment_shader_textured_smooth_alphatest_greater_assembly except for
 * the discard block, which is g_fragment_shader_textured_alphatest_
 * assembly's own GEQUAL mechanism (operand order rf15,rf10 and
 * setmsf.ifna, instead of the GREATER pair's rf10,rf15 and setmsf.ifa) --
 * see that shader's own comment for the derivation.
 */
static const char* g_fragment_shader_textured_smooth_alphatest_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",

    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red

    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green

    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue

    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha

    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf15", // ch3 = texel ch3 * vertex alpha (TLB slot 3)

    "fcmp.pushc -, rf15, rf10 ; nop", // IFA true means alpha >= threshold
    "setmsf.ifna -, 0 ; nop",         // discard when alpha < threshold; keep when alpha >= threshold

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * REMAINING alpha_func VARIANTS, textured + smooth. Last of the three
 * shapes. The preamble is g_fragment_shader_textured_smooth_
 * alphatest_greater_assembly's GL_MODULATE sequence verbatim
 * (texture fetch, four per-vertex color varyings, final modulate into
 * rf7/rf8/rf9/rf10), with each of the five discard blocks spliced in
 * on the FINAL post-modulation alpha -- matching GL semantics, where
 * alpha test applies to the fragment's final alpha and not the raw texel
 * alpha. See the untextured family's header comment for the derivation of
 * every discard block.
 */

/* GL_LESS, textured + smooth. */
static const char* g_fragment_shader_textured_smooth_alphatest_less_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",

    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    "nop ; nop ; ldvary.r0",   // load r/w
    "nop ; fmul r1, r0, rf0",  // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red

    "nop ; nop ; ldvary.r0",   // load g/w
    "nop ; fmul r1, r0, rf0",  // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green

    "nop ; nop ; ldvary.r0",   // load b/w
    "nop ; fmul r1, r0, rf0",  // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue

    "nop ; nop ; ldvary.r0",   // load a/w
    "nop ; fmul r1, r0, rf0",  // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha

    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf15", // ch3 = texel ch3 * vertex alpha (TLB slot 3)

    "fcmp.pushc -, rf15, rf10 ; nop", // IFA true means alpha >= threshold
    "setmsf.ifa -, 0 ; nop",          // discard when alpha >= threshold; keep when alpha < threshold

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* GL_LEQUAL, textured + smooth. */
static const char* g_fragment_shader_textured_smooth_alphatest_lequal_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",

    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    "nop ; nop ; ldvary.r0",   // load r/w
    "nop ; fmul r1, r0, rf0",  // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red

    "nop ; nop ; ldvary.r0",   // load g/w
    "nop ; fmul r1, r0, rf0",  // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green

    "nop ; nop ; ldvary.r0",   // load b/w
    "nop ; fmul r1, r0, rf0",  // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue

    "nop ; nop ; ldvary.r0",   // load a/w
    "nop ; fmul r1, r0, rf0",  // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha

    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf15", // ch3 = texel ch3 * vertex alpha (TLB slot 3)

    "fcmp.pushc -, rf10, rf15 ; nop", // IFA true means alpha <= threshold
    "setmsf.ifna -, 0 ; nop",         // discard when alpha > threshold; keep when alpha <= threshold

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* GL_EQUAL, textured + smooth. */
static const char* g_fragment_shader_textured_smooth_alphatest_equal_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",

    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    "nop ; nop ; ldvary.r0",   // load r/w
    "nop ; fmul r1, r0, rf0",  // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red

    "nop ; nop ; ldvary.r0",   // load g/w
    "nop ; fmul r1, r0, rf0",  // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green

    "nop ; nop ; ldvary.r0",   // load b/w
    "nop ; fmul r1, r0, rf0",  // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue

    "nop ; nop ; ldvary.r0",   // load a/w
    "nop ; fmul r1, r0, rf0",  // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha

    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf15", // ch3 = texel ch3 * vertex alpha (TLB slot 3)

    "fcmp.pushz -, rf15, rf10 ; nop", // Z flag: IFA true means alpha == threshold
    "setmsf.ifna -, 0 ; nop",         // discard when alpha != threshold

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* GL_NOTEQUAL, textured + smooth. */
static const char* g_fragment_shader_textured_smooth_alphatest_notequal_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",

    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    "nop ; nop ; ldvary.r0",   // load r/w
    "nop ; fmul r1, r0, rf0",  // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red

    "nop ; nop ; ldvary.r0",   // load g/w
    "nop ; fmul r1, r0, rf0",  // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green

    "nop ; nop ; ldvary.r0",   // load b/w
    "nop ; fmul r1, r0, rf0",  // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue

    "nop ; nop ; ldvary.r0",   // load a/w
    "nop ; fmul r1, r0, rf0",  // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha

    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf15", // ch3 = texel ch3 * vertex alpha (TLB slot 3)

    "fcmp.pushz -, rf15, rf10 ; nop", // Z flag: IFA true means alpha == threshold
    "setmsf.ifa -, 0 ; nop",          // discard when alpha == threshold

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* GL_NEVER, textured + smooth. Unconditional discard; ldunifrf.rf15 kept
 * unread on purpose -- see the untextured family's header comment. */
static const char* g_fragment_shader_textured_smooth_alphatest_never_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",

    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    "nop ; nop ; ldvary.r0",   // load r/w
    "nop ; fmul r1, r0, rf0",  // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red

    "nop ; nop ; ldvary.r0",   // load g/w
    "nop ; fmul r1, r0, rf0",  // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green

    "nop ; nop ; ldvary.r0",   // load b/w
    "nop ; fmul r1, r0, rf0",  // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue

    "nop ; nop ; ldvary.r0",   // load a/w
    "nop ; fmul r1, r0, rf0",  // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha

    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf15", // ch3 = texel ch3 * vertex alpha (TLB slot 3)

    "setmsf -, 0 ; nop",         // discard every fragment, unconditionally

    /* Passthrough Z write: see the untextured GL_GREATER variant for the
     * full derivation. Placed after the setmsf discard and before the
     * colour vfpacks -- the only legal slot. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config from uniform stream
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* ==================================================================
 * COMBINED FOG + ALPHA TEST
 *
 * These 14 variants serve a draw that asks for both: 7 compare functions
 * x 2 shapes, untextured and textured.
 * ================================================================== */

/*
 * Combined fog + alpha test (GL_GEQUAL), untextured. Spliced from the
 * untextured fog shader: the fog math, the fog/base register pairing
 * and the thrsw layout are copied VERBATIM so a combined draw fogs
 * identically to a fog-only draw. Added on top: the alpha threshold
 * uniform (rf15), the compare + setmsf discard, and the passthrough Z
 * write.
 *
 * draw.c writes the colour, fog and alpha_ref words in that order and the
 * TLB config word last, so tlbu picks up the config and not a colour value.
 */
static const char* g_fragment_shader_untextured_fog_alphatest_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = base red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = base green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = base blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3) -- never fogged
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf3/rf4/rf5 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",             // A
    "nop ; nop ; ldunifrf.rf4",             // B
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // linear factor
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",             // C*c + D*c*c
    "or exp, rf4, rf4 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf4",             // M
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",             // 1-M
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",             // fog factor
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // clamped to [0,1]
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushc -, rf15, rf10 ; nop",
    "setmsf.ifna -, 0 ; nop",
    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw
    /* Passthrough Z write: the FEP must stop writing depth because the
     * QPU does it here instead, so a discarded fragment leaves the depth
     * buffer alone. Placed after the setmsf discard and before the first
     * vfpack tlb -- the only legal slot -- and at least 3 ticks after the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Combined fog + alpha test (GL_GEQUAL), textured. Spliced from the
 * textured fog shader: the fog math, the fog/base register pairing
 * and the thrsw layout are copied VERBATIM so a combined draw fogs
 * identically to a fog-only draw. Added on top: the alpha threshold
 * uniform (rf15), the compare + setmsf discard, and the passthrough Z
 * write.
 *
 * draw.c writes the colour, fog and alpha_ref words in that order and the
 * TLB config word last, so tlbu picks up the config and not a colour value.
 */
static const char* g_fragment_shader_textured_fog_alphatest_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    /* COLOUR MODULATION -- see
     * g_fragment_shader_textured_alphatest_assembly for the derivation and
     * g_fragment_shader_textured_fog_assembly for why it sits before the fog
     * block. Fog rewrites rf7-rf9 only, so the alpha modulated here survives to
     * the blend unit. rf5 is dead after the TMU requests above. */
    "nop ; nop ; ldunifrf.rf5",
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf5",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf5 ; ldunifrf.rf11",

    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushc -, rf15, rf10 ; nop",
    "setmsf.ifna -, 0 ; nop",
    /* Passthrough Z write: the FEP must stop writing depth because the
     * QPU does it here instead, so a discarded fragment leaves the depth
     * buffer alone. Placed after the setmsf discard and before the first
     * vfpack tlb -- the only legal slot -- and at least 3 ticks after the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Combined fog + alpha test (GL_GREATER), untextured. Spliced from the
 * untextured fog shader: the fog math, the fog/base register pairing
 * and the thrsw layout are copied VERBATIM so a combined draw fogs
 * identically to a fog-only draw. Added on top: the alpha threshold
 * uniform (rf15), the compare + setmsf discard, and the passthrough Z
 * write.
 *
 * draw.c writes the colour, fog and alpha_ref words in that order and the
 * TLB config word last, so tlbu picks up the config and not a colour value.
 */
static const char* g_fragment_shader_untextured_fog_alphatest_greater_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = base red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = base green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = base blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3) -- never fogged
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf3/rf4/rf5 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",             // A
    "nop ; nop ; ldunifrf.rf4",             // B
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // linear factor
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",             // C*c + D*c*c
    "or exp, rf4, rf4 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf4",             // M
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",             // 1-M
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",             // fog factor
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // clamped to [0,1]
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushc -, rf10, rf15 ; nop",
    "setmsf.ifa -, 0 ; nop",
    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw
    /* Passthrough Z write: the FEP must stop writing depth because the
     * QPU does it here instead, so a discarded fragment leaves the depth
     * buffer alone. Placed after the setmsf discard and before the first
     * vfpack tlb -- the only legal slot -- and at least 3 ticks after the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Combined fog + alpha test (GL_GREATER), textured. Spliced from the
 * textured fog shader: the fog math, the fog/base register pairing
 * and the thrsw layout are copied VERBATIM so a combined draw fogs
 * identically to a fog-only draw. Added on top: the alpha threshold
 * uniform (rf15), the compare + setmsf discard, and the passthrough Z
 * write.
 *
 * draw.c writes the colour, fog and alpha_ref words in that order and the
 * TLB config word last, so tlbu picks up the config and not a colour value.
 */
static const char* g_fragment_shader_textured_fog_alphatest_greater_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    /* COLOUR MODULATION -- see
     * g_fragment_shader_textured_alphatest_assembly for the derivation and
     * g_fragment_shader_textured_fog_assembly for why it sits before the fog
     * block. Fog rewrites rf7-rf9 only, so the alpha modulated here survives to
     * the blend unit. rf5 is dead after the TMU requests above. */
    "nop ; nop ; ldunifrf.rf5",
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf5",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf5 ; ldunifrf.rf11",

    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushc -, rf10, rf15 ; nop",
    "setmsf.ifa -, 0 ; nop",
    /* Passthrough Z write: the FEP must stop writing depth because the
     * QPU does it here instead, so a discarded fragment leaves the depth
     * buffer alone. Placed after the setmsf discard and before the first
     * vfpack tlb -- the only legal slot -- and at least 3 ticks after the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Combined fog + alpha test (GL_LESS), untextured. Spliced from the
 * untextured fog shader: the fog math, the fog/base register pairing
 * and the thrsw layout are copied VERBATIM so a combined draw fogs
 * identically to a fog-only draw. Added on top: the alpha threshold
 * uniform (rf15), the compare + setmsf discard, and the passthrough Z
 * write.
 *
 * draw.c writes the colour, fog and alpha_ref words in that order and the
 * TLB config word last, so tlbu picks up the config and not a colour value.
 */
static const char* g_fragment_shader_untextured_fog_alphatest_less_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = base red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = base green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = base blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3) -- never fogged
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf3/rf4/rf5 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",             // A
    "nop ; nop ; ldunifrf.rf4",             // B
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // linear factor
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",             // C*c + D*c*c
    "or exp, rf4, rf4 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf4",             // M
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",             // 1-M
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",             // fog factor
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // clamped to [0,1]
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushc -, rf15, rf10 ; nop",
    "setmsf.ifa -, 0 ; nop",
    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw
    /* Passthrough Z write: the FEP must stop writing depth because the
     * QPU does it here instead, so a discarded fragment leaves the depth
     * buffer alone. Placed after the setmsf discard and before the first
     * vfpack tlb -- the only legal slot -- and at least 3 ticks after the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Combined fog + alpha test (GL_LESS), textured. Spliced from the
 * textured fog shader: the fog math, the fog/base register pairing
 * and the thrsw layout are copied VERBATIM so a combined draw fogs
 * identically to a fog-only draw. Added on top: the alpha threshold
 * uniform (rf15), the compare + setmsf discard, and the passthrough Z
 * write.
 *
 * draw.c writes the colour, fog and alpha_ref words in that order and the
 * TLB config word last, so tlbu picks up the config and not a colour value.
 */
static const char* g_fragment_shader_textured_fog_alphatest_less_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    /* COLOUR MODULATION -- see
     * g_fragment_shader_textured_alphatest_assembly for the derivation and
     * g_fragment_shader_textured_fog_assembly for why it sits before the fog
     * block. Fog rewrites rf7-rf9 only, so the alpha modulated here survives to
     * the blend unit. rf5 is dead after the TMU requests above. */
    "nop ; nop ; ldunifrf.rf5",
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf5",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf5 ; ldunifrf.rf11",

    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushc -, rf15, rf10 ; nop",
    "setmsf.ifa -, 0 ; nop",
    /* Passthrough Z write: the FEP must stop writing depth because the
     * QPU does it here instead, so a discarded fragment leaves the depth
     * buffer alone. Placed after the setmsf discard and before the first
     * vfpack tlb -- the only legal slot -- and at least 3 ticks after the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Combined fog + alpha test (GL_EQUAL), untextured. Spliced from the
 * untextured fog shader: the fog math, the fog/base register pairing
 * and the thrsw layout are copied VERBATIM so a combined draw fogs
 * identically to a fog-only draw. Added on top: the alpha threshold
 * uniform (rf15), the compare + setmsf discard, and the passthrough Z
 * write.
 *
 * draw.c writes the colour, fog and alpha_ref words in that order and the
 * TLB config word last, so tlbu picks up the config and not a colour value.
 */
static const char* g_fragment_shader_untextured_fog_alphatest_equal_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = base red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = base green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = base blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3) -- never fogged
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf3/rf4/rf5 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",             // A
    "nop ; nop ; ldunifrf.rf4",             // B
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // linear factor
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",             // C*c + D*c*c
    "or exp, rf4, rf4 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf4",             // M
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",             // 1-M
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",             // fog factor
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // clamped to [0,1]
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushz -, rf15, rf10 ; nop",
    "setmsf.ifna -, 0 ; nop",
    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw
    /* Passthrough Z write: the FEP must stop writing depth because the
     * QPU does it here instead, so a discarded fragment leaves the depth
     * buffer alone. Placed after the setmsf discard and before the first
     * vfpack tlb -- the only legal slot -- and at least 3 ticks after the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Combined fog + alpha test (GL_EQUAL), textured. Spliced from the
 * textured fog shader: the fog math, the fog/base register pairing
 * and the thrsw layout are copied VERBATIM so a combined draw fogs
 * identically to a fog-only draw. Added on top: the alpha threshold
 * uniform (rf15), the compare + setmsf discard, and the passthrough Z
 * write.
 *
 * draw.c writes the colour, fog and alpha_ref words in that order and the
 * TLB config word last, so tlbu picks up the config and not a colour value.
 */
static const char* g_fragment_shader_textured_fog_alphatest_equal_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    /* COLOUR MODULATION -- see
     * g_fragment_shader_textured_alphatest_assembly for the derivation and
     * g_fragment_shader_textured_fog_assembly for why it sits before the fog
     * block. Fog rewrites rf7-rf9 only, so the alpha modulated here survives to
     * the blend unit. rf5 is dead after the TMU requests above. */
    "nop ; nop ; ldunifrf.rf5",
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf5",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf5 ; ldunifrf.rf11",

    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushz -, rf15, rf10 ; nop",
    "setmsf.ifna -, 0 ; nop",
    /* Passthrough Z write: the FEP must stop writing depth because the
     * QPU does it here instead, so a discarded fragment leaves the depth
     * buffer alone. Placed after the setmsf discard and before the first
     * vfpack tlb -- the only legal slot -- and at least 3 ticks after the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Combined fog + alpha test (GL_LEQUAL), untextured. Spliced from the
 * untextured fog shader: the fog math, the fog/base register pairing
 * and the thrsw layout are copied VERBATIM so a combined draw fogs
 * identically to a fog-only draw. Added on top: the alpha threshold
 * uniform (rf15), the compare + setmsf discard, and the passthrough Z
 * write.
 *
 * draw.c writes the colour, fog and alpha_ref words in that order and the
 * TLB config word last, so tlbu picks up the config and not a colour value.
 */
static const char* g_fragment_shader_untextured_fog_alphatest_lequal_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = base red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = base green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = base blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3) -- never fogged
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf3/rf4/rf5 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",             // A
    "nop ; nop ; ldunifrf.rf4",             // B
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // linear factor
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",             // C*c + D*c*c
    "or exp, rf4, rf4 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf4",             // M
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",             // 1-M
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",             // fog factor
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // clamped to [0,1]
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushc -, rf10, rf15 ; nop",
    "setmsf.ifna -, 0 ; nop",
    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw
    /* Passthrough Z write: the FEP must stop writing depth because the
     * QPU does it here instead, so a discarded fragment leaves the depth
     * buffer alone. Placed after the setmsf discard and before the first
     * vfpack tlb -- the only legal slot -- and at least 3 ticks after the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Combined fog + alpha test (GL_LEQUAL), textured. Spliced from the
 * textured fog shader: the fog math, the fog/base register pairing
 * and the thrsw layout are copied VERBATIM so a combined draw fogs
 * identically to a fog-only draw. Added on top: the alpha threshold
 * uniform (rf15), the compare + setmsf discard, and the passthrough Z
 * write.
 *
 * draw.c writes the colour, fog and alpha_ref words in that order and the
 * TLB config word last, so tlbu picks up the config and not a colour value.
 */
static const char* g_fragment_shader_textured_fog_alphatest_lequal_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    /* COLOUR MODULATION -- see
     * g_fragment_shader_textured_alphatest_assembly for the derivation and
     * g_fragment_shader_textured_fog_assembly for why it sits before the fog
     * block. Fog rewrites rf7-rf9 only, so the alpha modulated here survives to
     * the blend unit. rf5 is dead after the TMU requests above. */
    "nop ; nop ; ldunifrf.rf5",
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf5",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf5 ; ldunifrf.rf11",

    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushc -, rf10, rf15 ; nop",
    "setmsf.ifna -, 0 ; nop",
    /* Passthrough Z write: the FEP must stop writing depth because the
     * QPU does it here instead, so a discarded fragment leaves the depth
     * buffer alone. Placed after the setmsf discard and before the first
     * vfpack tlb -- the only legal slot -- and at least 3 ticks after the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Combined fog + alpha test (GL_NOTEQUAL), untextured. Spliced from the
 * untextured fog shader: the fog math, the fog/base register pairing
 * and the thrsw layout are copied VERBATIM so a combined draw fogs
 * identically to a fog-only draw. Added on top: the alpha threshold
 * uniform (rf15), the compare + setmsf discard, and the passthrough Z
 * write.
 *
 * draw.c writes the colour, fog and alpha_ref words in that order and the
 * TLB config word last, so tlbu picks up the config and not a colour value.
 */
static const char* g_fragment_shader_untextured_fog_alphatest_notequal_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = base red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = base green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = base blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3) -- never fogged
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf3/rf4/rf5 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",             // A
    "nop ; nop ; ldunifrf.rf4",             // B
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // linear factor
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",             // C*c + D*c*c
    "or exp, rf4, rf4 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf4",             // M
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",             // 1-M
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",             // fog factor
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // clamped to [0,1]
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushz -, rf15, rf10 ; nop",
    "setmsf.ifa -, 0 ; nop",
    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw
    /* Passthrough Z write: the FEP must stop writing depth because the
     * QPU does it here instead, so a discarded fragment leaves the depth
     * buffer alone. Placed after the setmsf discard and before the first
     * vfpack tlb -- the only legal slot -- and at least 3 ticks after the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Combined fog + alpha test (GL_NOTEQUAL), textured. Spliced from the
 * textured fog shader: the fog math, the fog/base register pairing
 * and the thrsw layout are copied VERBATIM so a combined draw fogs
 * identically to a fog-only draw. Added on top: the alpha threshold
 * uniform (rf15), the compare + setmsf discard, and the passthrough Z
 * write.
 *
 * draw.c writes the colour, fog and alpha_ref words in that order and the
 * TLB config word last, so tlbu picks up the config and not a colour value.
 */
static const char* g_fragment_shader_textured_fog_alphatest_notequal_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    /* COLOUR MODULATION -- see
     * g_fragment_shader_textured_alphatest_assembly for the derivation and
     * g_fragment_shader_textured_fog_assembly for why it sits before the fog
     * block. Fog rewrites rf7-rf9 only, so the alpha modulated here survives to
     * the blend unit. rf5 is dead after the TMU requests above. */
    "nop ; nop ; ldunifrf.rf5",
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf5",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf5 ; ldunifrf.rf11",

    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushz -, rf15, rf10 ; nop",
    "setmsf.ifa -, 0 ; nop",
    /* Passthrough Z write: the FEP must stop writing depth because the
     * QPU does it here instead, so a discarded fragment leaves the depth
     * buffer alone. Placed after the setmsf discard and before the first
     * vfpack tlb -- the only legal slot -- and at least 3 ticks after the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Combined fog + alpha test (GL_NEVER), untextured. Spliced from the
 * untextured fog shader: the fog math, the fog/base register pairing
 * and the thrsw layout are copied VERBATIM so a combined draw fogs
 * identically to a fog-only draw. Added on top: the alpha threshold
 * uniform (rf15), the compare + setmsf discard, and the passthrough Z
 * write.
 *
 * draw.c writes the colour, fog and alpha_ref words in that order and the
 * TLB config word last, so tlbu picks up the config and not a colour value.
 */
static const char* g_fragment_shader_untextured_fog_alphatest_never_assembly[] = {
    "nop ; nop ; ldunifrf.rf7",  // rf7  = base red   (uniform 0)
    "nop ; nop ; ldunifrf.rf8",  // rf8  = base green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = base blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3) -- never fogged
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf3/rf4/rf5 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",             // A
    "nop ; nop ; ldunifrf.rf4",             // B
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // linear factor
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",             // C*c + D*c*c
    "or exp, rf4, rf4 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf4",             // M
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",             // 1-M
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",             // fog factor
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // clamped to [0,1]
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "setmsf -, 0 ; nop",
    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw
    /* Passthrough Z write: the FEP must stop writing depth because the
     * QPU does it here instead, so a discarded fragment leaves the depth
     * buffer alone. Placed after the setmsf discard and before the first
     * vfpack tlb -- the only legal slot -- and at least 3 ticks after the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Combined fog + alpha test (GL_NEVER), textured. Spliced from the
 * textured fog shader: the fog math, the fog/base register pairing
 * and the thrsw layout are copied VERBATIM so a combined draw fogs
 * identically to a fog-only draw. Added on top: the alpha threshold
 * uniform (rf15), the compare + setmsf discard, and the passthrough Z
 * write.
 *
 * draw.c writes the colour, fog and alpha_ref words in that order and the
 * TLB config word last, so tlbu picks up the config and not a colour value.
 */
static const char* g_fragment_shader_textured_fog_alphatest_never_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    /* COLOUR MODULATION -- see
     * g_fragment_shader_textured_alphatest_assembly for the derivation and
     * g_fragment_shader_textured_fog_assembly for why it sits before the fog
     * block. Fog rewrites rf7-rf9 only, so the alpha modulated here survives to
     * the blend unit. rf5 is dead after the TMU requests above. */
    "nop ; nop ; ldunifrf.rf5",
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5",
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf5",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf5 ; ldunifrf.rf11",

    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "setmsf -, 0 ; nop",
    /* Passthrough Z write: the FEP must stop writing depth because the
     * QPU does it here instead, so a discarded fragment leaves the depth
     * buffer alone. Placed after the setmsf discard and before the first
     * vfpack tlb -- the only legal slot -- and at least 3 ticks after the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84 TLB
     * depth-config word draw.c appends to the fragment uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* ==================================================================
 * SMOOTH FOG
 *
 * These 9 variants cover the smooth shape: untextured, textured, and
 * textured with each of the 7 alpha compare functions. There is no
 * untextured smooth alphatest shader to pair with -- alpha test on an
 * untextured smooth draw matches no predicate at all, a separate gap.
 * ================================================================== */

/*
 * Untextured + smooth + fog. Colour comes from the varyings (rf7..rf10) as in
 * the plain smooth shader; the fog lerp is copied verbatim from the
 * untextured fog shader and operates on the same rf7/rf8/rf9.
 */
static const char* g_fragment_shader_untextured_smooth_fog_assembly[] = {
    "nop ; nop ; ldvary.r0",   // load r/w
    "nop ; fmul r1, r0, rf0",  // r1 = (r/w) * w
    "fadd rf7, r1, r5 ; nop", // rf7 = true red
    "nop ; nop ; ldvary.r0",   // load g/w
    "nop ; fmul r1, r0, rf0",  // r1 = (g/w) * w
    "fadd rf8, r1, r5 ; nop", // rf8 = true green
    "nop ; nop ; ldvary.r0",   // load b/w
    "nop ; fmul r1, r0, rf0",  // r1 = (b/w) * w
    "fadd rf9, r1, r5 ; nop", // rf9 = true blue
    "nop ; nop ; ldvary.r0",   // load a/w
    "nop ; fmul r1, r0, rf0",  // r1 = (a/w) * w
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24", // rf10 = true alpha
    /* draw.c writes 4 fixed-colour words for EVERY untextured draw,
     * including smooth ones that take their colour from varyings. They
     * are unused here, but ldunifrf is sequential: without consuming them
     * the fog loads below would read col[0..3] instead of the fog values.
     * rf24 is scratch -- nothing in this shader reads it. */
    "nop ; nop ; ldunifrf.rf24", // consume col[1], unused
    "nop ; nop ; ldunifrf.rf24", // consume col[2], unused
    "nop ; nop ; ldunifrf.rf24", // consume col[3], unused
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf3/rf4/rf5 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",             // A
    "nop ; nop ; ldunifrf.rf4",             // B
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // linear factor
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",             // C*c + D*c*c
    "or exp, rf4, rf4 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf4",             // M
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",             // 1-M
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",             // fog factor
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",             // clamped to [0,1]
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop",
    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- satisfies the >=3-instruction gap before the next thrsw
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * UNTEXTURED SMOOTH + ALPHA TEST, seven compare functions, without and with fog.
 * Each is the untextured smooth (or smooth fog) shader with the threshold read
 * and that function's discard block spliced in, lifted from the FLAT untextured
 * family. The four ldunifrf.rf24 reads step over the flat-colour words the
 * untextured uniform branch writes whatever the shade model is, exactly as
 * untextured_smooth_point_smooth does.
 */
static const char* g_fragment_shader_untextured_smooth_alphatest_assembly[] = {
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf7, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf8, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf9, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf15",
    "fcmp.pushc -, rf15, rf10 ; nop",
    "setmsf.ifna -, 0 ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "nop ; nop",
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

static const char* g_fragment_shader_untextured_smooth_alphatest_greater_assembly[] = {
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf7, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf8, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf9, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf15",
    "fcmp.pushc -, rf10, rf15 ; nop",
    "setmsf.ifa -, 0 ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "nop ; nop",
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

static const char* g_fragment_shader_untextured_smooth_alphatest_less_assembly[] = {
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf7, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf8, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf9, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf15",
    "fcmp.pushc -, rf15, rf10 ; nop",
    "setmsf.ifa -, 0 ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "nop ; nop",
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

static const char* g_fragment_shader_untextured_smooth_alphatest_equal_assembly[] = {
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf7, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf8, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf9, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf15",
    "fcmp.pushz -, rf15, rf10 ; nop",
    "setmsf.ifna -, 0 ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "nop ; nop",
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

static const char* g_fragment_shader_untextured_smooth_alphatest_lequal_assembly[] = {
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf7, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf8, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf9, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf15",
    "fcmp.pushc -, rf10, rf15 ; nop",
    "setmsf.ifna -, 0 ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "nop ; nop",
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

static const char* g_fragment_shader_untextured_smooth_alphatest_notequal_assembly[] = {
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf7, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf8, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf9, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf15",
    "fcmp.pushz -, rf15, rf10 ; nop",
    "setmsf.ifa -, 0 ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "nop ; nop",
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

static const char* g_fragment_shader_untextured_smooth_alphatest_never_assembly[] = {
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf7, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf8, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf9, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf15",
    "setmsf -, 0 ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "nop ; nop",
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

static const char* g_fragment_shader_untextured_smooth_fog_alphatest_assembly[] = {
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf7, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf8, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf9, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",
    "nop ; nop ; ldunifrf.rf4",
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",
    "or exp, rf4, rf4 ; nop",
    "nop ; nop",
    "nop ; nop ; ldunifrf.rf4",
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop ; ldunifrf.rf15",
    "fcmp.pushc -, rf15, rf10 ; nop",
    "setmsf.ifna -, 0 ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "nop ; nop",
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

static const char* g_fragment_shader_untextured_smooth_fog_alphatest_greater_assembly[] = {
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf7, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf8, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf9, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",
    "nop ; nop ; ldunifrf.rf4",
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",
    "or exp, rf4, rf4 ; nop",
    "nop ; nop",
    "nop ; nop ; ldunifrf.rf4",
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop ; ldunifrf.rf15",
    "fcmp.pushc -, rf10, rf15 ; nop",
    "setmsf.ifa -, 0 ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "nop ; nop",
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

static const char* g_fragment_shader_untextured_smooth_fog_alphatest_less_assembly[] = {
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf7, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf8, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf9, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",
    "nop ; nop ; ldunifrf.rf4",
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",
    "or exp, rf4, rf4 ; nop",
    "nop ; nop",
    "nop ; nop ; ldunifrf.rf4",
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop ; ldunifrf.rf15",
    "fcmp.pushc -, rf15, rf10 ; nop",
    "setmsf.ifa -, 0 ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "nop ; nop",
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

static const char* g_fragment_shader_untextured_smooth_fog_alphatest_equal_assembly[] = {
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf7, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf8, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf9, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",
    "nop ; nop ; ldunifrf.rf4",
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",
    "or exp, rf4, rf4 ; nop",
    "nop ; nop",
    "nop ; nop ; ldunifrf.rf4",
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop ; ldunifrf.rf15",
    "fcmp.pushz -, rf15, rf10 ; nop",
    "setmsf.ifna -, 0 ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "nop ; nop",
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

static const char* g_fragment_shader_untextured_smooth_fog_alphatest_lequal_assembly[] = {
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf7, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf8, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf9, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",
    "nop ; nop ; ldunifrf.rf4",
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",
    "or exp, rf4, rf4 ; nop",
    "nop ; nop",
    "nop ; nop ; ldunifrf.rf4",
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop ; ldunifrf.rf15",
    "fcmp.pushc -, rf10, rf15 ; nop",
    "setmsf.ifna -, 0 ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "nop ; nop",
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

static const char* g_fragment_shader_untextured_smooth_fog_alphatest_notequal_assembly[] = {
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf7, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf8, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf9, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",
    "nop ; nop ; ldunifrf.rf4",
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",
    "or exp, rf4, rf4 ; nop",
    "nop ; nop",
    "nop ; nop ; ldunifrf.rf4",
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop ; ldunifrf.rf15",
    "fcmp.pushz -, rf15, rf10 ; nop",
    "setmsf.ifa -, 0 ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "nop ; nop",
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

static const char* g_fragment_shader_untextured_smooth_fog_alphatest_never_assembly[] = {
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf7, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf8, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf9, r1, r5 ; nop",
    "nop ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    "nop ; nop ; ldunifrf.rf24",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; nop ; ldunifrf.rf3",
    "nop ; nop ; ldunifrf.rf4",
    "nop ; fmul rf4, rf4, rf1",
    "fadd rf3, rf3, rf4 ; nop ; ldunifrf.rf4",
    "nop ; fmul rf4, rf4, rf1 ; ldunifrf.rf5",
    "nop ; fmul rf5, rf5, rf1",
    "nop ; fmul rf5, rf5, rf1",
    "fadd rf4, rf4, rf5 ; nop",
    "or exp, rf4, rf4 ; nop",
    "nop ; nop",
    "nop ; nop ; ldunifrf.rf4",
    "nop ; fmul rf3, rf3, rf4",
    "fsub rf5, 0x3f800000, rf4 ; nop",
    "nop ; fmul rf5, rf5, r4",
    "fadd rf3, rf3, rf5 ; nop",
    "fmax rf3, rf3, 0 ; nop",
    "or rf4, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf3, rf3, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf7, rf7, rf4 ; nop",
    "nop ; fmul rf7, rf7, rf3",
    "fadd rf7, rf7, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf8, rf8, rf4 ; nop",
    "nop ; fmul rf8, rf8, rf3",
    "fadd rf8, rf8, rf4 ; nop ; ldunifrf.rf4",
    "fsub rf9, rf9, rf4 ; nop",
    "nop ; fmul rf9, rf9, rf3",
    "fadd rf9, rf9, rf4 ; nop ; ldunifrf.rf15",
    "setmsf -, 0 ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "nop ; nop",
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * Textured + smooth + fog. The texel x vertex-colour modulate is untouched;
 * fog is applied to its result, so it composes exactly as the flat textured
 * fog shader does.
 */
static const char* g_fragment_shader_textured_smooth_fog_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)
    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red
    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green
    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue
    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha
    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf11", // ch3 = texel ch3 * vertex alpha (TLB slot 3)
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Textured + smooth + fog + alpha test (GL_GEQUAL).
 * Fog never touches rf10, so the alpha operand stays valid where the
 * discard reads it.
 */
static const char* g_fragment_shader_textured_smooth_fog_alphatest_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)
    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red
    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green
    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue
    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha
    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf11", // ch3 = texel ch3 * vertex alpha (TLB slot 3)
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushc -, rf15, rf10 ; nop",
    "setmsf.ifna -, 0 ; nop",
    /* Passthrough Z write: the QPU takes over the depth write so a
     * discarded fragment leaves the depth buffer alone. After the
     * setmsf, before the first vfpack tlb, and >= 3 ticks past the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84
     * TLB depth-config word draw.c appends to the uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Textured + smooth + fog + alpha test (GL_GREATER).
 * Fog never touches rf10, so the alpha operand stays valid where the
 * discard reads it.
 */
static const char* g_fragment_shader_textured_smooth_fog_alphatest_greater_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)
    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red
    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green
    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue
    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha
    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf11", // ch3 = texel ch3 * vertex alpha (TLB slot 3)
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushc -, rf10, rf15 ; nop",
    "setmsf.ifa -, 0 ; nop",
    /* Passthrough Z write: the QPU takes over the depth write so a
     * discarded fragment leaves the depth buffer alone. After the
     * setmsf, before the first vfpack tlb, and >= 3 ticks past the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84
     * TLB depth-config word draw.c appends to the uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Textured + smooth + fog + alpha test (GL_LESS).
 * Fog never touches rf10, so the alpha operand stays valid where the
 * discard reads it.
 */
static const char* g_fragment_shader_textured_smooth_fog_alphatest_less_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)
    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red
    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green
    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue
    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha
    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf11", // ch3 = texel ch3 * vertex alpha (TLB slot 3)
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushc -, rf15, rf10 ; nop",
    "setmsf.ifa -, 0 ; nop",
    /* Passthrough Z write: the QPU takes over the depth write so a
     * discarded fragment leaves the depth buffer alone. After the
     * setmsf, before the first vfpack tlb, and >= 3 ticks past the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84
     * TLB depth-config word draw.c appends to the uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Textured + smooth + fog + alpha test (GL_EQUAL).
 * Fog never touches rf10, so the alpha operand stays valid where the
 * discard reads it.
 */
static const char* g_fragment_shader_textured_smooth_fog_alphatest_equal_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)
    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red
    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green
    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue
    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha
    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf11", // ch3 = texel ch3 * vertex alpha (TLB slot 3)
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushz -, rf15, rf10 ; nop",
    "setmsf.ifna -, 0 ; nop",
    /* Passthrough Z write: the QPU takes over the depth write so a
     * discarded fragment leaves the depth buffer alone. After the
     * setmsf, before the first vfpack tlb, and >= 3 ticks past the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84
     * TLB depth-config word draw.c appends to the uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Textured + smooth + fog + alpha test (GL_LEQUAL).
 * Fog never touches rf10, so the alpha operand stays valid where the
 * discard reads it.
 */
static const char* g_fragment_shader_textured_smooth_fog_alphatest_lequal_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)
    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red
    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green
    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue
    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha
    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf11", // ch3 = texel ch3 * vertex alpha (TLB slot 3)
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushc -, rf10, rf15 ; nop",
    "setmsf.ifna -, 0 ; nop",
    /* Passthrough Z write: the QPU takes over the depth write so a
     * discarded fragment leaves the depth buffer alone. After the
     * setmsf, before the first vfpack tlb, and >= 3 ticks past the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84
     * TLB depth-config word draw.c appends to the uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Textured + smooth + fog + alpha test (GL_NOTEQUAL).
 * Fog never touches rf10, so the alpha operand stays valid where the
 * discard reads it.
 */
static const char* g_fragment_shader_textured_smooth_fog_alphatest_notequal_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)
    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red
    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green
    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue
    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha
    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf11", // ch3 = texel ch3 * vertex alpha (TLB slot 3)
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "fcmp.pushz -, rf15, rf10 ; nop",
    "setmsf.ifa -, 0 ; nop",
    /* Passthrough Z write: the QPU takes over the depth write so a
     * discarded fragment leaves the depth buffer alone. After the
     * setmsf, before the first vfpack tlb, and >= 3 ticks past the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84
     * TLB depth-config word draw.c appends to the uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Textured + smooth + fog + alpha test (GL_NEVER).
 * Fog never touches rf10, so the alpha operand stays valid where the
 * discard reads it.
 */
static const char* g_fragment_shader_textured_smooth_fog_alphatest_never_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)
    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop", // rf20 = true vertex red
    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop", // rf21 = true vertex green
    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21", // rf22 = true vertex blue
    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20", // rf23 = true vertex alpha
    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf11", // ch3 = texel ch3 * vertex alpha (TLB slot 3)
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop ; ldunifrf.rf15",
    /* The alpha threshold load sits BELOW the fog block: draw.c writes the
     * eight fog words before alpha_ref, so this load must follow them or the
     * whole uniform stream shifts and tlbu takes the wrong TLB config word. */
    "setmsf -, 0 ; nop",
    /* Passthrough Z write: the QPU takes over the depth write so a
     * discarded fragment leaves the depth buffer alone. After the
     * setmsf, before the first vfpack tlb, and >= 3 ticks past the
     * first thrsw of the last-thrsw pair. Consumes the 0xffffff84
     * TLB depth-config word draw.c appends to the uniform stream. */
    "or tlbu, rf10, rf10 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* ==================================================================
 * MULTITEXTURE FOG
 *
 * The three multitexture env modes with fog.
 * ================================================================== */

/*
 * Multitexture (GL_MODULATE) + fog. Spliced from the
 * multitexture shader: both texture units are combined exactly as
 * there, then the fog lerp -- copied verbatim from the other fog
 * shaders -- is applied to the combined rf7/rf8/rf9 immediately before
 * the colour vfpacks.
 *
 * Safe to splice there: only rf7..rf10 are live at that point, so the
 * fog block's rf11/rf12/rf13 scratch cannot clash with the unit-1 texel
 * registers (rf18..rf23) this shader uses earlier and has finished with.
 */
static const char* g_fragment_shader_multitexture_fog_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "or tmus, rf6, rf6 ; nop", /* triggers unit 0's fetch, queued */
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf17, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "nop ; nop ; thrsw", /* last-thrsw signal, part 1 of 2 */
    "nop ; nop ; thrsw",                  /* last-thrsw signal, part 2 of 2 */
    "or tmus, rf17, rf17 ; nop",          /* triggers unit 1's fetch, queued */
    "nop ; nop ; ldtmu.rf4",  // unit0 blue_green
    "nop ; nop ; ldtmu.rf3",  // unit0 red_alpha
    "nop ; nop ; ldtmu.rf19", // unit1 blue_green
    "nop ; fmul rf7, rf4.l, rf19.l ; ldtmu.rf18", // unit1 red_alpha
    "nop ; fmul rf8, rf4.h, rf19.h",
    "nop ; fmul rf9, rf3.l, rf18.l",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "nop ; fmul rf10, rf3.h, rf18.h ; ldunifrf.rf11",
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Multitexture (GL_ADD) + fog: g_fragment_shader_multitexture_fog_assembly
 * with the multitexture_add combine in place of the multiply. The fog block
 * and its uniform stream are unchanged, so the uniforms draw.c writes for the
 * modulate fog shader serve this one as they are.
 */
static const char* g_fragment_shader_multitexture_add_fog_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "or tmus, rf6, rf6 ; nop", /* triggers unit 0's fetch, queued */
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf17, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "nop ; nop ; thrsw", /* last-thrsw signal, part 1 of 2 */
    "nop ; nop ; thrsw",                  /* last-thrsw signal, part 2 of 2 */
    "or tmus, rf17, rf17 ; nop",          /* triggers unit 1's fetch, queued */
    "nop ; nop ; ldtmu.rf4",  // unit0 blue_green
    "nop ; nop ; ldtmu.rf3",  // unit0 red_alpha
    "nop ; nop ; ldtmu.rf19", // unit1 blue_green
    "or rf20, 0x3f800000, 0x3f800000 ; nop ; ldtmu.rf18", // unit1 red_alpha
    "fadd rf7, rf4.l, rf19.l ; nop",
    "fadd rf8, rf4.h, rf19.h ; nop",
    "fadd rf9, rf3.l, rf18.l ; nop",
    "nop ; fmul rf10, rf3.h, rf18.h",
    "fmin rf7, rf7, rf20 ; nop",
    "fmin rf8, rf8, rf20 ; nop",
    /* EYE DISTANCE for the fog: rf1 = U0*W + U1*Z + U2 (three uniforms ahead of
     * A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "fmin rf9, rf9, rf20 ; nop ; ldunifrf.rf11",
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // final thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};
/*
 * Multitexture (GL_DECAL) + fog. Spliced from the
 * multitexture_decal shader: both texture units are combined exactly as
 * there, then the fog lerp -- copied verbatim from the other fog
 * shaders -- is applied to the combined rf7/rf8/rf9 immediately before
 * the colour vfpacks.
 *
 * Safe to splice there: only rf7..rf10 are live at that point, so the
 * fog block's rf11/rf12/rf13 scratch cannot clash with the unit-1 texel
 * registers (rf18..rf23) this shader uses earlier and has finished with.
 */
static const char* g_fragment_shader_multitexture_decal_fog_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf17, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf17, rf17 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf3",
    "nop ; nop ; ldtmu.rf19",
    "nop ; fmov rf7, rf4.l ; ldtmu.rf18",
    "nop ; fmov rf8, rf4.h",
    "nop ; fmov rf9, rf3.l",
    "fsub r0, rf19.l, rf7 ; nop",  // r0 = unit1_blue - unit0_blue
    "nop ; fmul r0, r0, rf18.h",    // r0 *= unit1_alpha
    "fadd rf7, rf7, r0 ; nop",    // rf7 = result_blue
    "fsub r0, rf19.h, rf8 ; nop",
    "nop ; fmul r0, r0, rf18.h",
    "fadd rf8, rf8, r0 ; nop",
    "fsub r0, rf18.l, rf9 ; nop",
    "nop ; fmul r0, r0, rf18.h",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul rf5, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, rf5 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub rf5, rf5, rf5 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub rf5, rf5, rf1 ; nop",
    "fmax rf1, rf1, rf5 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "fadd rf9, rf9, r0 ; nop ; ldunifrf.rf11",
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf3.h ; nop",
    "nop                   ; nop",
};
/*
 * Multitexture (GL_REPLACE) + fog. Spliced from the
 * multitexture_replace shader: both texture units are combined exactly as
 * there, then the fog lerp -- copied verbatim from the other fog
 * shaders -- is applied to the combined rf7/rf8/rf9 immediately before
 * the colour vfpacks.
 *
 * Safe to splice there: only rf7..rf10 are live at that point, so the
 * fog block's rf11/rf12/rf13 scratch cannot clash with the unit-1 texel
 * registers (rf18..rf23) this shader uses earlier and has finished with.
 */
static const char* g_fragment_shader_multitexture_replace_fog_assembly[] = {
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf17, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd tmut, r1, r5 ; nop",
    "nop ; nop",
    "nop ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf17, rf17 ; nop",
    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf3",
    "nop ; nop ; ldtmu.rf19",
    "nop ; fmov rf7, rf4.l ; ldtmu.rf18",
    "nop ; fmov rf8, rf4.h",
    "nop ; fmov rf9, rf3.l",
    "nop ; fmov rf20, rf19.l",
    "nop ; fmov rf21, rf19.h",
    "nop ; fmov rf22, rf18.l",
    "nop ; fmov rf23, rf18.h",
    "or rf7, rf20, rf20 ; nop",
    "or rf8, rf21, rf21 ; nop",
    "or rf9, rf22, rf22 ; nop",
    /* EYE DISTANCE for the fog: rf1 = |U0*W + U1*Z + U2| (three uniforms ahead
     * of A, draw.c). A perspective projection gives U0 = 1, U1 = U2 = 0 -- W;
     * glOrtho, where W is 1, gives the eye z from the window Z in rf2. */
    "nop ; nop ; ldunif",                  // U0
    "nop ; fmul rf1, rf0, r5 ; ldunif",    // U0*W; U1
    "nop ; fmul r0, rf2, r5 ; ldunif",     // U1*Z; U2
    "fadd rf1, rf1, r0 ; nop",
    "fadd rf1, rf1, r5 ; nop",             // the eye distance
    "fsub r0, r0, r0 ; nop",              // 0 (it holds U1*Z, finite)
    "fsub r0, r0, rf1 ; nop",
    "fmax rf1, rf1, r0 ; nop",             // |c|: GL's distance, as Mesa's EYE_PLANE_ABSOLUTE
    "or rf10, rf23, rf23 ; nop ; ldunifrf.rf11",
    /* Unified fog factor: all three GL modes from uniforms.
     *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c),   c = rf1 = eye distance (the block above)
     * LINEAR sets M=1 with A,B from start/end; EXP sets C=-d*log2(e); EXP2
     * sets D=-d*d*log2(e). Same constants MESA precomputes in
     * st_nir_lower_fog.c. One sequence serves every mode, so a mode change
     * needs no new shader variant. 2^x is the QPU SFU, where MESA lowers
     * nir_fexp2 on this hardware.
     *
     * Only rf11/rf12/rf13 are needed: each uniform is consumed as it arrives and
     * the colour lerp runs one channel at a time. */
    "nop ; nop ; ldunifrf.rf12",             // B
    "nop ; fmul rf12, rf12, rf1",
    "fadd rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // linear factor
    "nop ; fmul rf12, rf12, rf1 ; ldunifrf.rf13",
    "nop ; fmul rf13, rf13, rf1",
    "nop ; fmul rf13, rf13, rf1",
    "fadd rf12, rf12, rf13 ; nop",             // C*c + D*c*c
    "or exp, rf12, rf12 ; nop",               // SFU: r4 = 2^x
    "nop ; nop",                            // SFU latency
    "nop ; nop ; ldunifrf.rf12",             // M
    "nop ; fmul rf11, rf11, rf12",
    "fsub rf13, 0x3f800000, rf12 ; nop",             // 1-M
    "nop ; fmul rf13, rf13, r4",
    "fadd rf11, rf11, rf13 ; nop",             // fog factor
    "fmax rf11, rf11, 0 ; nop",
    "or rf12, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf11, rf11, rf12 ; nop ; ldunifrf.rf12",             // clamped to [0,1]
    "fsub rf7, rf7, rf12 ; nop",
    "nop ; fmul rf7, rf7, rf11",
    "fadd rf7, rf7, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf8, rf8, rf12 ; nop",
    "nop ; fmul rf8, rf8, rf11",
    "fadd rf8, rf8, rf12 ; nop ; ldunifrf.rf12",
    "fsub rf9, rf9, rf12 ; nop",
    "nop ; fmul rf9, rf9, rf11",
    "fadd rf9, rf9, rf12 ; nop",
    "vfpack tlb, rf7, rf8  ; nop ; thrsw",
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* ==================================================================
 * LIT VERTEX SHADERS  --  code slots 64 and 65
 *
 * These are VERTEX shaders sitting in the middle of the fragment-shader
 * region of this file, and that is deliberate rather than untidy: a code
 * slot is TYPE-AGNOSTIC. draw.c sets
 * fragment_shader_code_address_rshift_3 and
 * vertex_shader_code_address_rshift_3 as two INDEPENDENT addresses into
 * the same shader_code_mem, and the layout already interleaves the two
 * kinds (slot 0 vertex, 1 coordinate, 2 fragment, 3 fragment, 4 vertex).
 * So a fragment slot can host a vertex shader, as slots 64 and 65 do. The
 * allocation does not enter into it -- it is sized from the packed shaders.
 *
 * Slots 90 and 91 are dead. Their ADJACENCY buys nothing: the shaders are
 * packed end to end with a 256-instruction buffer, so a long variant simply
 * takes more bytes.
 *
 * DERIVATION. Each of these is g_vertex_shader_smooth_assembly (or its
 * textured twin) with the per-vertex COLOUR input replaced by the
 * per-vertex NORMAL. The whole matrix-multiply core, the screen-space
 * conversion and the Z scale/offset block are byte-for-byte the
 * originals, copied rather than re-derived, for the reason that shader's
 * own comment gives: a transcription error must not be able to creep into
 * the part of the shader that is unrelated to what changes.
 *
 * Dropping the colour input is what pays for the normal. GL fixed-function
 * lighting ignores the per-vertex colour entirely, so a lit draw carries
 * no colour attribute record -- which means the normal costs no extra
 * record, no extra varying, and FEWER VPM input words than the unlit
 * shader it came from (6 against 7 untextured, 8 against 9 textured).
 *
 * THESE COMPUTE THE LIGHTING. The bodies below normalize and evaluate the GL
 * terms, and milestone_l76_lighting_no_lights measures the resulting colours
 * against the equation on hardware.
 * ================================================================== */

static const char* g_vertex_shader_lit_assembly[] =
{
    "or rf3, 0x3f800000, 0x3f800000 ; nop", // w_m = 1.0

    "nop ; nop ; ldunifrf.rf10", // scale_p

    /* Separate Y-axis screen-space scale -- rf16, since rf14/15 are
     * already taken by color b/a in this variant (see
     * g_vertex_shader_assembly's own comment). */
    "nop ; nop ; ldunifrf.rf16", // scale_p_y

    "ldvpmv_in rf0,  0 ; nop", // x_m
    "ldvpmv_in rf1,  1 ; nop", // y_m
    "ldvpmv_in rf2,  2 ; nop", // z_m

    /* THE NORMAL, object space, in the three registers that hold colour
     * r/g/b -- chosen for the same reason: the matrix-multiply section
     * below never touches rf11/rf12/rf14, so a value parked here survives
     * it without a save/restore.
     *
     * VPM input words are 0-2 position + 3-5 normal = SIX, one word FEWER
     * than the smooth shader this is derived from, because the lit path
     * drops the per-vertex colour record (GL lighting ignores vertex
     * colour). So six words still fit one 8-word VPM sector and
     * vertex_shader_input_vpm_segment_size stays 1. */
    "ldvpmv_in rf11,  3 ; nop", // normal x
    "ldvpmv_in rf12,  4 ; nop", // normal y
    "ldvpmv_in rf14,  5 ; nop", // normal z

    /* Alpha, constant 1.0 in the register that holds colour a. */
    "or rf15, 0x3f800000, 0x3f800000 ; nop", // a = 1.0
    /* Matrix multiply -- byte-for-byte identical to g_vertex_shader_assembly. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf7, rf7, r0 ; nop",

    "or recip, rf7, rf7 ; nop",
    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf16", // scale_p_y, not the shared scale_p
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values; the lighting tail (draw.c: modelview, normal matrix,
     * light) follows them, read from the eye-space block below on -- so these
     * two reads must stay between the matrix and the tail's first word. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf23",          // viewport z scale  (context->sz)   // not rf0: rf0-rf2 must keep the object position
    "nop ; fmul rf13, rf13, rf23 ; ldunifrf.rf24",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf24 ; nop",

    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",

    /* ---- EYE-SPACE LIGHTING. rf4..rf9 are all dead from here: rf4-rf7
     * held the clip position and rf8/rf9 the screen x/y, both already
     * written to the VPM above. ---- */
    "nop ; nop ; ldunif",                   // mv11
    "nop ; fmul rf4, rf0, r5 ; ldunif",      // mv12
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv13
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv14
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv21
    "nop ; fmul rf5, rf0, r5 ; ldunif",      // mv22
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv23
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv24
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv31
    "nop ; fmul rf6, rf0, r5 ; ldunif",      // mv32
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv33
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv34
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // it11
    "nop ; fmul rf7, rf11, r5 ; ldunif",      // it12
    "nop ; fmul r0, rf12, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it13
    "nop ; fmul r0, rf14, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it21
    "nop ; fmul rf8, rf11, r5 ; ldunif",      // it22
    "nop ; fmul r0, rf12, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it23
    "nop ; fmul r0, rf14, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it31
    "nop ; fmul rf9, rf11, r5 ; ldunif",      // it32
    "nop ; fmul r0, rf12, r5",
    "fadd rf9, rf9, r0 ; nop ; ldunif",      // it33
    "nop ; fmul r0, rf14, r5",
    "fadd rf9, rf9, r0 ; nop",
    /* Renormalise in eye space: |N_eye| is not the object-space |n|. */
    "nop ; fmul r0, rf7, rf7",
    "nop ; fmul r1, rf8, rf8",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf9",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop",
    "nop ; fmul rf7, rf7, r4",
    "nop ; fmul rf8, rf8, r4",
    "nop ; fmul rf9, rf9, r4",

    /* ---------------------------------------------------------------- LIGHTING
     * Eye space, one light, ambient + diffuse + specular.
     *
     * r4 IS FREE HERE. It carried 1/w from "or recip, rf7, rf7" up to the
     * "stvpmv 3, r4" above, and nothing reads that value again, so the SFU
     * lookups from there on -- the rsqrt that renormalised N above, and the
     * rsqrt and log/exp lookups below -- can use it without disturbing the
     * matrix core. The block
     * sits between the position stores and the colour stores for exactly that
     * reason.
     *
     * THE UNIFORM TAIL IS POSITIONAL -- ldunif carries no address. It is read
     * in this order and the CPU writes it in this order (draw.c's lit tail,
     * words 21..34): light position (3), shininess (1), diffuse product (3),
     * specular product (3), base colour (3), alpha (1) -- FOURTEEN words, and
     * fourteen instructions minimum: one signal field per instruction is a
     * hardware floor.
     *
     * Words 0..20 of the tail (modelview 12, normal matrix 9) are read in the
     * eye-space block above, right after z_scale/z_offset; nothing else may
     * read the stream in between, or every later word arrives one place off.
     *
     * Every operand pair keeps to at most TWO register-file reads, which is the
     * port limit; partial products live in the accumulators r0-r2.
     */

    /* Zero, made by subtracting rf3 from itself -- the idiom the screen-space
     * conversion above already uses. rf3 holds w_m (1.0, or the real w in the real-w
     * shapes), finite, so rf3 - rf3 is an exact zero and needs no constant. */
    "fsub rf18, rf3, rf3 ; nop",

    /* L = light_position_eye - vertex_position_eye. The light position is in
     * eye space already: GL transforms it by the modelview in force at
     * glLightfv(GL_POSITION) time, and light.c stores it so. */
    "nop ; nop ; ldunif",
    "fsub rf19, r5, rf4 ; nop ; ldunif",
    "fsub rf20, r5, rf5 ; nop ; ldunif",
    "fsub rf21, r5, rf6 ; fmul r0, rf19, rf19",

    /* |L|^2, then r4 = 1/|L|. THE NORMALIZE IS REQUIRED, not an option: the
     * light is positional (w != 0), so GL defines the direction per vertex as
     * normalize(P_light - P_vertex). A constant direction would flatten the
     * specular highlight to one value across a whole surface. */
    "nop ; fmul r1, rf20, rf20",
    "fadd r0, r0, r1 ; fmul r2, rf21, rf21",
    "fadd r0, r0, r2 ; nop",
    /* Magic-waddr SFU, never the ALU-op rsqrt spelling: the validator's
     * sfu_writes counter only inspects magic writes, so the ALU-op form's r4
     * latency is unchecked and a violation would assemble clean and fail on
     * hardware. This form ships in four fragment shaders. */
    "or rsqrt, r0, r0 ; nop",
    /* Exactly ONE instruction between the SFU write and the r4 read. V is
     * eye-space (0,0,1), a constant, so H = L + z needs no uniform and the
     * gap is a nop. */
    "nop ; nop",
    "nop ; fmul rf19, rf19, r4",
    "nop ; fmul rf20, rf20, r4",
    "nop ; fmul rf21, rf21, r4",

    /* H = Lhat + V, the half vector. V is the eye-space view direction
     * (0,0,1), constant: GL_LIGHT_MODEL_LOCAL_VIEWER is not implemented, so
     * the viewer is at infinity. */
    "or rf25, rf19, rf19 ; nop",
    "or rf26, rf20, rf20 ; nop",
    "fadd rf27, rf21, rf3 ; nop",

    "nop ; fmul r0, rf25, rf25",
    "nop ; fmul r1, rf26, rf26",
    "fadd r0, r0, r1 ; fmul r2, rf27, rf27",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop ; ldunif",                  // latency slot; r5 = shininess
    "nop ; fmul rf25, rf25, r4",
    "nop ; fmul rf26, rf26, r4",
    "nop ; fmul rf27, rf27, r4",

    /* N . Lhat, clamped at zero. N is the eye-space normal, renormalised
     * after the inverse-transpose multiply above -- always, so GL_NORMALIZE
     * is in effect whatever glEnable says (context.h, Normalize_State). */
    "nop ; fmul r0, rf7, rf19",
    "nop ; fmul r1, rf8, rf20",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf21",
    "fadd r0, r0, r2 ; nop",
    "fmax rf28, r0, rf18 ; nop",

    /* N . Hhat, clamped at zero. fmax and not a predicated write: the only
     * conditional register writes in this whole tree are a fragment-stage
     * setmsf, and there are zero examples of predication to copy. */
    "nop ; fmul r0, rf7, rf25",
    "nop ; fmul r1, rf8, rf26",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf27",
    "fadd r0, r0, r2 ; nop",
    /* Clamped to 2^-8 and NOT to zero, which the log below requires: log2(0) is
     * -inf, and shininess 0 would then give 0 * -inf = NaN where GL wants 1. At
     * 2^-8 the smallest representable result is 2^-8 raised to the shininess,
     * which is zero in eight bits for any exponent above 3, so nothing visible
     * changes and the NaN cannot arise. */
    "fmax log, r0, 0x3b800000 ; nop",

    /* (N.Hhat) ^ shininess = exp2(shininess * log2(N.Hhat)), for ANY shininess in
     * GL's [0,128] rather than the fixed exponent repeated squaring would give.
     * Both SFU forms are the magic-waddr spelling, as the fog shaders' `exp` is.
     *
     * The result STAYS IN r4 and is used from there by the specular multiplies
     * below -- no SFU lookup follows, so nothing disturbs it, and skipping the
     * move back to a register is what pays for the log and exp. */
    "nop ; fmul r1, rf28, 0x43000000",   /* specular gate: N.L x 2^7 (log latency slot) */
    "nop ; fmul r0, r4, r5",
    "nop ; fmul r1, r1, 0x43000000",
    "nop ; fmul r1, r1, 0x43000000",
    "fmin r1, r1, 0x3f800000 ; nop",    /* step = min(N.L x 2^21, 1): 1 where N.L >= 2^-21, 0 where N.L <= 0 */
    "fsub r1, r1, 0x3f800000 ; nop",
    "nop ; fmul r1, r1, 0x43000000",    /* (step - 1) x 128 */
    "fadd r0, r0, r1 ; nop",            /* no highlight where N.L <= 0 (GL 1.1 2.13.1) */
    "or exp, r0, r0 ; nop",
    "nop ; nop",

    /* colour = base + diffuse_product * (N.L) + specular_product * (N.H)^shininess.
     * The products are folded on the CPU (light.c), so no light x material
     * multiply happens per vertex. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf30, r5, rf28 ; ldunif",
    "nop ; fmul rf31, r5, rf28 ; ldunif",
    "nop ; fmul rf22, r5, rf28 ; ldunif",
    "nop ; fmul r0, r5, r4 ; ldunif",
    "fadd rf30, rf30, r0 ; fmul r1, r5, r4 ; ldunif",
    "fadd rf31, rf31, r1 ; fmul r2, r5, r4 ; ldunif",
    "fadd rf22, rf22, r2 ; nop",
    "fadd rf30, rf30, r5 ; nop ; ldunif",
    "fadd rf31, rf31, r5 ; nop ; ldunif",
    "fadd rf22, rf22, r5 ; nop ; ldunif",
    "or rf15, r5, r5 ; nop",

    /* GL clamps the final vertex colour to [0,1]. Only the upper clamp is
     * needed: every term above is non-negative, the two dot products having
     * been clamped at zero already. */
    "fmin rf11, rf30, rf3 ; nop",
    "fmin rf12, rf31, rf3 ; nop",
    "fmin rf14, rf22, rf3 ; nop",

    "stvpmv 4, rf11 ; nop", // lit colour r
    "stvpmv 5, rf12 ; nop", // lit colour g
    "stvpmv 6, rf14 ; nop", // lit colour b
    "stvpmv 7, rf15 ; nop", // a = 1.0

    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/*
 * LIT, UNTEXTURED, with GL_COLOR_MATERIAL. lit
 * plus the K1 half of light.c's fold: the vertex colour arrives as a fourth
 * attribute at VPM inputs 6..9 and each channel gains
 * C * (K1base + K1diff * N.L + K1spec * spec). With a mode that tracks nothing
 * every K1 is zero and this computes exactly what the host shader does.
 */
static const char* g_vertex_shader_lit_colormaterial_assembly[] = {
    "or rf3, 0x3f800000, 0x3f800000 ; nop", // w_m = 1.0

    "nop ; nop ; ldunifrf.rf10", // scale_p

    /* Separate Y-axis screen-space scale -- rf16, since rf14/15 are
     * already taken by color b/a in this variant (see
     * g_vertex_shader_assembly's own comment). */
    "nop ; nop ; ldunifrf.rf16", // scale_p_y

    "ldvpmv_in rf0,  0 ; nop", // x_m
    "ldvpmv_in rf1,  1 ; nop", // y_m
    "ldvpmv_in rf2,  2 ; nop", // z_m

    /* THE NORMAL, object space, in the three registers that hold colour
     * r/g/b -- chosen for the same reason: the matrix-multiply section
     * below never touches rf11/rf12/rf14, so a value parked here survives
     * it without a save/restore.
     *
     * VPM input words are 0-2 position + 3-5 normal = SIX, one word FEWER
     * than the smooth shader this is derived from, because the lit path
     * drops the per-vertex colour record (GL lighting ignores vertex
     * colour). So six words still fit one 8-word VPM sector and
     * vertex_shader_input_vpm_segment_size stays 1. */
    "ldvpmv_in rf11,  3 ; nop", // normal x
    "ldvpmv_in rf12,  4 ; nop", // normal y
    "ldvpmv_in rf14,  5 ; nop", // normal z

    /* Alpha, constant 1.0 in the register that holds colour a. */
    "or rf15, 0x3f800000, 0x3f800000 ; nop", // a = 1.0
    /* Matrix multiply -- byte-for-byte identical to g_vertex_shader_assembly. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf7, rf7, r0 ; nop",

    "or recip, rf7, rf7 ; nop",
    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf16", // scale_p_y, not the shared scale_p
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values; the lighting tail (draw.c: modelview, normal matrix,
     * light) follows them, read from the eye-space block below on -- so these
     * two reads must stay between the matrix and the tail's first word. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf23",          // viewport z scale  (context->sz)   // not rf0: rf0-rf2 must keep the object position
    "nop ; fmul rf13, rf13, rf23 ; ldunifrf.rf24",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf24 ; nop",

    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",

    /* ---- EYE-SPACE LIGHTING. rf4..rf9 are all dead from here: rf4-rf7
     * held the clip position and rf8/rf9 the screen x/y, both already
     * written to the VPM above. ---- */
    "nop ; nop ; ldunif",                   // mv11
    "nop ; fmul rf4, rf0, r5 ; ldunif",      // mv12
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv13
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv14
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv21
    "nop ; fmul rf5, rf0, r5 ; ldunif",      // mv22
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv23
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv24
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv31
    "nop ; fmul rf6, rf0, r5 ; ldunif",      // mv32
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv33
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv34
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // it11
    "nop ; fmul rf7, rf11, r5 ; ldunif",      // it12
    "nop ; fmul r0, rf12, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it13
    "nop ; fmul r0, rf14, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it21
    "nop ; fmul rf8, rf11, r5 ; ldunif",      // it22
    "nop ; fmul r0, rf12, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it23
    "nop ; fmul r0, rf14, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it31
    "nop ; fmul rf9, rf11, r5 ; ldunif",      // it32
    "nop ; fmul r0, rf12, r5",
    "fadd rf9, rf9, r0 ; nop ; ldunif",      // it33
    "nop ; fmul r0, rf14, r5",
    "fadd rf9, rf9, r0 ; nop",
    /* Renormalise in eye space: |N_eye| is not the object-space |n|. */
    "nop ; fmul r0, rf7, rf7",
    "nop ; fmul r1, rf8, rf8",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf9",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop",
    "nop ; fmul rf7, rf7, r4",
    "nop ; fmul rf8, rf8, r4",
    "nop ; fmul rf9, rf9, r4",

    /* ---------------------------------------------------------------- LIGHTING
     * Eye space, one light, ambient + diffuse + specular.
     *
     * r4 IS FREE HERE. It carried 1/w from "or recip, rf7, rf7" up to the
     * "stvpmv 3, r4" above, and nothing reads that value again, so the SFU
     * lookups from there on -- the rsqrt that renormalised N above, and the
     * rsqrt and log/exp lookups below -- can use it without disturbing the
     * matrix core. The block
     * sits between the position stores and the colour stores for exactly that
     * reason.
     *
     * THE UNIFORM TAIL IS POSITIONAL -- ldunif carries no address. It is read
     * in this order and the CPU writes it in this order (draw.c's lit tail,
     * words 21..34): light position (3), shininess (1), diffuse product (3),
     * specular product (3), base colour (3), alpha (1) -- FOURTEEN words, and
     * fourteen instructions minimum: one signal field per instruction is a
     * hardware floor.
     *
     * Words 0..20 of the tail (modelview 12, normal matrix 9) are read in the
     * eye-space block above, right after z_scale/z_offset; nothing else may
     * read the stream in between, or every later word arrives one place off.
     *
     * Every operand pair keeps to at most TWO register-file reads, which is the
     * port limit; partial products live in the accumulators r0-r2.
     */

    /* Zero, made by subtracting rf3 from itself -- the idiom the screen-space
     * conversion above already uses. rf3 holds w_m (1.0, or the real w in the real-w
     * shapes), finite, so rf3 - rf3 is an exact zero and needs no constant. */
    "fsub rf18, rf3, rf3 ; nop",

    /* L = light_position_eye - vertex_position_eye. The light position is in
     * eye space already: GL transforms it by the modelview in force at
     * glLightfv(GL_POSITION) time, and light.c stores it so. */
    "nop ; nop ; ldunif",
    "fsub rf19, r5, rf4 ; nop ; ldunif",
    "fsub rf20, r5, rf5 ; nop ; ldunif",
    "fsub rf21, r5, rf6 ; fmul r0, rf19, rf19",

    /* |L|^2, then r4 = 1/|L|. THE NORMALIZE IS REQUIRED, not an option: the
     * light is positional (w != 0), so GL defines the direction per vertex as
     * normalize(P_light - P_vertex). A constant direction would flatten the
     * specular highlight to one value across a whole surface. */
    "nop ; fmul r1, rf20, rf20",
    "fadd r0, r0, r1 ; fmul r2, rf21, rf21",
    "fadd r0, r0, r2 ; nop",
    /* Magic-waddr SFU, never the ALU-op rsqrt spelling: the validator's
     * sfu_writes counter only inspects magic writes, so the ALU-op form's r4
     * latency is unchecked and a violation would assemble clean and fail on
     * hardware. This form ships in four fragment shaders. */
    "or rsqrt, r0, r0 ; nop",
    /* Exactly ONE instruction between the SFU write and the r4 read. V is
     * eye-space (0,0,1), a constant, so H = L + z needs no uniform and the
     * gap is a nop. */
    "nop ; nop",
    "nop ; fmul rf19, rf19, r4",
    "nop ; fmul rf20, rf20, r4",
    "nop ; fmul rf21, rf21, r4",

    /* H = Lhat + V, the half vector. V is the eye-space view direction
     * (0,0,1), constant: GL_LIGHT_MODEL_LOCAL_VIEWER is not implemented, so
     * the viewer is at infinity. */
    "or rf25, rf19, rf19 ; nop",
    "or rf26, rf20, rf20 ; nop",
    "fadd rf27, rf21, rf3 ; nop",

    "nop ; fmul r0, rf25, rf25",
    "nop ; fmul r1, rf26, rf26",
    "fadd r0, r0, r1 ; fmul r2, rf27, rf27",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop ; ldunif",                  // latency slot; r5 = shininess
    "nop ; fmul rf25, rf25, r4",
    "nop ; fmul rf26, rf26, r4",
    "nop ; fmul rf27, rf27, r4",

    /* N . Lhat, clamped at zero. N is the eye-space normal, renormalised
     * after the inverse-transpose multiply above -- always, so GL_NORMALIZE
     * is in effect whatever glEnable says (context.h, Normalize_State). */
    "nop ; fmul r0, rf7, rf19",
    "nop ; fmul r1, rf8, rf20",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf21",
    "fadd r0, r0, r2 ; nop",
    "fmax rf28, r0, rf18 ; nop",

    /* N . Hhat, clamped at zero. fmax and not a predicated write: the only
     * conditional register writes in this whole tree are a fragment-stage
     * setmsf, and there are zero examples of predication to copy. */
    "nop ; fmul r0, rf7, rf25",
    "nop ; fmul r1, rf8, rf26",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf27",
    "fadd r0, r0, r2 ; nop",
    /* Clamped to 2^-8 and NOT to zero, which the log below requires: log2(0) is
     * -inf, and shininess 0 would then give 0 * -inf = NaN where GL wants 1. At
     * 2^-8 the smallest representable result is 2^-8 raised to the shininess,
     * which is zero in eight bits for any exponent above 3, so nothing visible
     * changes and the NaN cannot arise. */
    "fmax log, r0, 0x3b800000 ; nop",

    /* (N.Hhat) ^ shininess = exp2(shininess * log2(N.Hhat)), for ANY shininess in
     * GL's [0,128] rather than the fixed exponent repeated squaring would give.
     * Both SFU forms are the magic-waddr spelling, as the fog shaders' `exp` is.
     *
     * The result STAYS IN r4 and is used from there by the specular multiplies
     * below -- no SFU lookup follows, so nothing disturbs it, and skipping the
     * move back to a register is what pays for the log and exp. */
    "nop ; fmul r1, rf28, 0x43000000",   /* specular gate: N.L x 2^7 (log latency slot) */
    "nop ; fmul r0, r4, r5",
    "nop ; fmul r1, r1, 0x43000000",
    "nop ; fmul r1, r1, 0x43000000",
    "fmin r1, r1, 0x3f800000 ; nop",    /* step = min(N.L x 2^21, 1): 1 where N.L >= 2^-21, 0 where N.L <= 0 */
    "fsub r1, r1, 0x3f800000 ; nop",
    "nop ; fmul r1, r1, 0x43000000",    /* (step - 1) x 128 */
    "fadd r0, r0, r1 ; nop",            /* no highlight where N.L <= 0 (GL 1.1 2.13.1) */
    "or exp, r0, r0 ; nop",
    "nop ; nop",

    /* colour = base + diffuse_product * (N.L) + specular_product * (N.H)^shininess.
     * The products are folded on the CPU (light.c), so no light x material
     * multiply happens per vertex. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf30, r5, rf28 ; ldunif",
    "nop ; fmul rf31, r5, rf28 ; ldunif",
    "nop ; fmul rf22, r5, rf28 ; ldunif",
    "nop ; fmul r0, r5, r4 ; ldunif",
    "fadd rf30, rf30, r0 ; fmul r1, r5, r4 ; ldunif",
    "fadd rf31, rf31, r1 ; fmul r2, r5, r4 ; ldunif",
    "fadd rf22, rf22, r2 ; nop",
    "fadd rf30, rf30, r5 ; nop ; ldunif",
    "fadd rf31, rf31, r5 ; nop ; ldunif",
    "fadd rf22, rf22, r5 ; nop ; ldunif",
    "or rf15, r5, r5 ; nop",
    /* ---- GL_COLOR_MATERIAL: the K1 half of the folded terms ---- */
    "ldvpmv_in rf5, 6 ; nop",
    "ldvpmv_in rf6, 7 ; nop",
    "ldvpmv_in rf7, 8 ; nop",
    "ldvpmv_in rf8, 9 ; nop",
    /* k per channel: base + diffuse*N.L + specular*spec. The tail is
     * grouped by channel, so each group is three consecutive words. */
    "nop ; nop ; ldunif",
    "or rf0, r5, r5 ; nop ; ldunif",
    "nop ; fmul r0, r5, rf28 ; ldunif",
    "nop ; fmul r1, r5, r4 ; ldunif",
    "fadd r0, r0, r1 ; nop",
    "fadd rf0, rf0, r0 ; nop",
    "or rf1, r5, r5 ; nop ; ldunif",
    "nop ; fmul r0, r5, rf28 ; ldunif",
    "nop ; fmul r1, r5, r4 ; ldunif",
    "fadd r0, r0, r1 ; nop",
    "fadd rf1, rf1, r0 ; nop",
    "or rf2, r5, r5 ; nop ; ldunif",
    "nop ; fmul r0, r5, rf28 ; ldunif",
    "nop ; fmul r1, r5, r4 ; ldunif",
    "fadd r0, r0, r1 ; nop",
    "fadd rf2, rf2, r0 ; nop",
    /* accumulate C * k, and the alpha scale still sitting in r5 */
    "nop ; fmul r0, rf0, rf5",
    "nop ; fmul r1, rf1, rf6",
    "nop ; fmul r2, rf2, rf7",
    "fadd rf30, rf30, r0 ; nop",
    "fadd rf31, rf31, r1 ; fmul r0, r5, rf8",
    "fadd rf22, rf22, r2 ; nop",
    "fadd rf15, rf15, r0 ; nop",

    /* GL clamps the final vertex colour to [0,1]. Only the upper clamp is
     * needed: every term above is non-negative, the two dot products having
     * been clamped at zero already. */
    "fmin rf11, rf30, rf3 ; nop",
    "fmin rf12, rf31, rf3 ; nop",
    "fmin rf14, rf22, rf3 ; nop",

    "stvpmv 4, rf11 ; nop", // lit colour r
    "stvpmv 5, rf12 ; nop", // lit colour g
    "stvpmv 6, rf14 ; nop", // lit colour b
    "stvpmv 7, rf15 ; nop", // a = 1.0

    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};


static const char* g_vertex_shader_lit_textured_assembly[] =
{
    "or rf3, 0x3f800000, 0x3f800000 ; nop", // w_m = 1.0

    "nop ; nop ; ldunifrf.rf10", // scale_p

    /* Separate Y-axis screen-space scale -- rf18, since rf14-17 are
     * already taken by color r/g/b/a in this variant. */
    "nop ; nop ; ldunifrf.rf18", // scale_p_y

    "ldvpmv_in rf0,  0 ; nop", // x_m
    "ldvpmv_in rf1,  1 ; nop", // y_m
    "ldvpmv_in rf2,  2 ; nop", // z_m

    "ldvpmv_in rf11,  3 ; nop", // s
    "ldvpmv_in rf12,  4 ; nop", // t

    /* THE NORMAL, object space, in the registers that hold colour r/g/b,
     * for the same reason as in the untextured variant above: the
     * matrix-multiply section never touches them.
     *
     * VPM input words are 0-2 position + 3-4 s,t + 5-7 normal = EIGHT, one
     * word fewer than the smooth textured shader, the colour record being
     * dropped for a lit draw. Eight is exactly one sector; the field stays
     * at the 2 the combined path already sets, which is harmless. */
    "ldvpmv_in rf14,  5 ; nop", // normal x
    "ldvpmv_in rf15,  6 ; nop", // normal y
    "ldvpmv_in rf16,  7 ; nop", // normal z

    /* Alpha, constant 1.0. */
    "or rf17, 0x3f800000, 0x3f800000 ; nop", // a = 1.0
    /* Matrix multiply -- byte-for-byte identical to g_vertex_shader_assembly. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf7, rf7, r0 ; nop",

    "or recip, rf7, rf7 ; nop",
    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf18", // scale_p_y, not the shared scale_p
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values; the lighting tail (draw.c: modelview, normal matrix,
     * light) follows them, read from the eye-space block below on -- so these
     * two reads must stay between the matrix and the tail's first word. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf19",          // viewport z scale  (context->sz)   // not rf0: rf0-rf2 must keep the object position
    "nop ; fmul rf13, rf13, rf19 ; ldunifrf.rf20",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf20 ; nop",

    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",

    /* ---- EYE-SPACE LIGHTING. rf4..rf9 are all dead from here: rf4-rf7
     * held the clip position and rf8/rf9 the screen x/y, both already
     * written to the VPM above. ---- */
    "nop ; nop ; ldunif",                   // mv11
    "nop ; fmul rf4, rf0, r5 ; ldunif",      // mv12
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv13
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv14
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv21
    "nop ; fmul rf5, rf0, r5 ; ldunif",      // mv22
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv23
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv24
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv31
    "nop ; fmul rf6, rf0, r5 ; ldunif",      // mv32
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv33
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv34
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // it11
    "nop ; fmul rf7, rf14, r5 ; ldunif",      // it12
    "nop ; fmul r0, rf15, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it13
    "nop ; fmul r0, rf16, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it21
    "nop ; fmul rf8, rf14, r5 ; ldunif",      // it22
    "nop ; fmul r0, rf15, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it23
    "nop ; fmul r0, rf16, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it31
    "nop ; fmul rf9, rf14, r5 ; ldunif",      // it32
    "nop ; fmul r0, rf15, r5",
    "fadd rf9, rf9, r0 ; nop ; ldunif",      // it33
    "nop ; fmul r0, rf16, r5",
    "fadd rf9, rf9, r0 ; nop",
    /* Renormalise in eye space: |N_eye| is not the object-space |n|. */
    "nop ; fmul r0, rf7, rf7",
    "nop ; fmul r1, rf8, rf8",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf9",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop",
    "nop ; fmul rf7, rf7, r4",
    "nop ; fmul rf8, rf8, r4",
    "nop ; fmul rf9, rf9, r4",

    /* ---------------------------------------------------------------- LIGHTING
     * Eye space, one light, ambient + diffuse + specular.
     *
     * r4 IS FREE HERE. It carried 1/w from "or recip, rf7, rf7" up to the
     * "stvpmv 3, r4" above, and nothing reads that value again, so the SFU
     * lookups from there on -- the rsqrt that renormalised N above, and the
     * rsqrt and log/exp lookups below -- can use it without disturbing the
     * matrix core. The block
     * sits between the position stores and the colour stores for exactly that
     * reason.
     *
     * THE UNIFORM TAIL IS POSITIONAL -- ldunif carries no address. It is read
     * in this order and the CPU writes it in this order (draw.c's lit tail,
     * words 21..34): light position (3), shininess (1), diffuse product (3),
     * specular product (3), base colour (3), alpha (1) -- FOURTEEN words, and
     * fourteen instructions minimum: one signal field per instruction is a
     * hardware floor.
     *
     * Words 0..20 of the tail (modelview 12, normal matrix 9) are read in the
     * eye-space block above, right after z_scale/z_offset; nothing else may
     * read the stream in between, or every later word arrives one place off.
     *
     * Every operand pair keeps to at most TWO register-file reads, which is the
     * port limit; partial products live in the accumulators r0-r2.
     */

    /* Zero, made by subtracting rf3 from itself -- the idiom the screen-space
     * conversion above already uses. rf3 holds w_m (1.0, or the real w in the real-w
     * shapes), finite, so rf3 - rf3 is an exact zero and needs no constant. */
    "fsub rf22, rf3, rf3 ; nop",

    /* L = light_position_eye - vertex_position_eye. The light position is in
     * eye space already: GL transforms it by the modelview in force at
     * glLightfv(GL_POSITION) time, and light.c stores it so. */
    "nop ; nop ; ldunif",
    "fsub rf23, r5, rf4 ; nop ; ldunif",
    "fsub rf24, r5, rf5 ; nop ; ldunif",
    "fsub rf25, r5, rf6 ; fmul r0, rf23, rf23",

    /* |L|^2, then r4 = 1/|L|. THE NORMALIZE IS REQUIRED, not an option: the
     * light is positional (w != 0), so GL defines the direction per vertex as
     * normalize(P_light - P_vertex). A constant direction would flatten the
     * specular highlight to one value across a whole surface. */
    "nop ; fmul r1, rf24, rf24",
    "fadd r0, r0, r1 ; fmul r2, rf25, rf25",
    "fadd r0, r0, r2 ; nop",
    /* Magic-waddr SFU, never the ALU-op rsqrt spelling: the validator's
     * sfu_writes counter only inspects magic writes, so the ALU-op form's r4
     * latency is unchecked and a violation would assemble clean and fail on
     * hardware. This form ships in four fragment shaders. */
    "or rsqrt, r0, r0 ; nop",
    /* Exactly ONE instruction between the SFU write and the r4 read. V is
     * eye-space (0,0,1), a constant, so H = L + z needs no uniform and the
     * gap is a nop. */
    "nop ; nop",
    "nop ; fmul rf23, rf23, r4",
    "nop ; fmul rf24, rf24, r4",
    "nop ; fmul rf25, rf25, r4",

    /* H = Lhat + V, the half vector. V is the eye-space view direction
     * (0,0,1), constant: GL_LIGHT_MODEL_LOCAL_VIEWER is not implemented, so
     * the viewer is at infinity. */
    "or rf26, rf23, rf23 ; nop",
    "or rf27, rf24, rf24 ; nop",
    "fadd rf28, rf25, rf3 ; nop",

    "nop ; fmul r0, rf26, rf26",
    "nop ; fmul r1, rf27, rf27",
    "fadd r0, r0, r1 ; fmul r2, rf28, rf28",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop ; ldunif",                  // latency slot; r5 = shininess
    "nop ; fmul rf26, rf26, r4",
    "nop ; fmul rf27, rf27, r4",
    "nop ; fmul rf28, rf28, r4",

    /* N . Lhat, clamped at zero. N is the eye-space normal, renormalised
     * after the inverse-transpose multiply above -- always, so GL_NORMALIZE
     * is in effect whatever glEnable says (context.h, Normalize_State). */
    "nop ; fmul r0, rf7, rf23",
    "nop ; fmul r1, rf8, rf24",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf25",
    "fadd r0, r0, r2 ; nop",
    "fmax rf29, r0, rf22 ; nop",

    /* N . Hhat, clamped at zero. fmax and not a predicated write: the only
     * conditional register writes in this whole tree are a fragment-stage
     * setmsf, and there are zero examples of predication to copy. */
    "nop ; fmul r0, rf7, rf26",
    "nop ; fmul r1, rf8, rf27",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf28",
    "fadd r0, r0, r2 ; nop",
    /* Clamped to 2^-8 and NOT to zero, which the log below requires: log2(0) is
     * -inf, and shininess 0 would then give 0 * -inf = NaN where GL wants 1. At
     * 2^-8 the smallest representable result is 2^-8 raised to the shininess,
     * which is zero in eight bits for any exponent above 3, so nothing visible
     * changes and the NaN cannot arise. */
    "fmax rf30, r0, 0x3b800000 ; nop",

    /* (N.Hhat) ^ shininess = exp2(shininess * log2(N.Hhat)), for ANY shininess in
     * GL's [0,128] rather than the fixed exponent repeated squaring would give.
     * Both SFU forms are the magic-waddr spelling, as the fog shaders' `exp` is.
     *
     * The result STAYS IN r4 and is used from there by the specular multiplies
     * below -- no SFU lookup follows, so nothing disturbs it, and skipping the
     * move back to a register is what pays for the log and exp. */
    "or log, rf30, rf30 ; nop",
    "nop ; fmul r1, rf29, 0x43000000",   /* specular gate: N.L x 2^7 (log latency slot) */
    "nop ; fmul r0, r4, r5",
    "nop ; fmul r1, r1, 0x43000000",
    "nop ; fmul r1, r1, 0x43000000",
    "fmin r1, r1, 0x3f800000 ; nop",    /* step = min(N.L x 2^21, 1): 1 where N.L >= 2^-21, 0 where N.L <= 0 */
    "fsub r1, r1, 0x3f800000 ; nop",
    "nop ; fmul r1, r1, 0x43000000",    /* (step - 1) x 128 */
    "fadd r0, r0, r1 ; nop",            /* no highlight where N.L <= 0 (GL 1.1 2.13.1) */
    "or exp, r0, r0 ; nop",
    "nop ; nop",

    /* colour = base + diffuse_product * (N.L) + specular_product * (N.H)^shininess.
     * The products are folded on the CPU (light.c), so no light x material
     * multiply happens per vertex. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf31, r5, rf29 ; ldunif",
    "nop ; fmul rf3, r5, rf29 ; ldunif",
    "nop ; fmul rf4, r5, rf29 ; ldunif",
    "nop ; fmul r0, r5, r4 ; ldunif",
    "fadd rf31, rf31, r0 ; fmul r1, r5, r4 ; ldunif",
    "fadd rf3, rf3, r1 ; fmul r2, r5, r4 ; ldunif",
    "fadd rf4, rf4, r2 ; nop",
    "fadd rf31, rf31, r5 ; nop ; ldunif",
    "fadd rf3, rf3, r5 ; nop ; ldunif",
    "fadd rf4, rf4, r5 ; nop ; ldunif",
    "or rf17, r5, r5 ; nop",

    /* GL clamps the final vertex colour to [0,1]. Only the upper clamp is
     * needed: every term above is non-negative, the two dot products having
     * been clamped at zero already.
     *
     * 1.0 IS REMATERIALISED HERE, and not taken from rf3 the way the untextured
     * twin does it. This variant reuses rf3 as its GREEN accumulator above --
     * legal, w_m being dead by then -- so clamping against rf3 would clamp
     * every channel against green. rf30 is dead after the log above. */
    "or rf30, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf14, rf31, rf30 ; nop",
    "fmin rf15, rf3,  rf30 ; nop",
    "fmin rf16, rf4,  rf30 ; nop",

    "stvpmv 4, rf11 ; nop", // s
    "stvpmv 5, rf12 ; nop", // t
    "stvpmv 6, rf14 ; nop", // lit colour r
    "stvpmv 7, rf15 ; nop", // lit colour g
    "stvpmv 8, rf16 ; nop", // lit colour b
    "stvpmv 9, rf17 ; nop", // a = 1.0

    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/*
 * LIT, TEXTURED, GL_SEPARATE_SPECULAR_COLOR: lit_textured with the specular
 * term stored apart, as three more varyings, for
 * FRAGMENT_TEXTURED_SMOOTH_SEPSPEC. Up to the colour block it is lit_textured
 * line for line; the uniform stream is the same.
 */
static const char* g_vertex_shader_lit_textured_sepspec_assembly[] =
{
    "or rf3, 0x3f800000, 0x3f800000 ; nop", // w_m = 1.0

    "nop ; nop ; ldunifrf.rf10", // scale_p

    /* Separate Y-axis screen-space scale -- rf18, since rf14-17 are
     * already taken by color r/g/b/a in this variant. */
    "nop ; nop ; ldunifrf.rf18", // scale_p_y

    "ldvpmv_in rf0,  0 ; nop", // x_m
    "ldvpmv_in rf1,  1 ; nop", // y_m
    "ldvpmv_in rf2,  2 ; nop", // z_m

    "ldvpmv_in rf11,  3 ; nop", // s
    "ldvpmv_in rf12,  4 ; nop", // t

    /* THE NORMAL, object space, in the registers that hold colour r/g/b,
     * for the same reason as in the untextured variant above: the
     * matrix-multiply section never touches them.
     *
     * VPM input words are 0-2 position + 3-4 s,t + 5-7 normal = EIGHT, one
     * word fewer than the smooth textured shader, the colour record being
     * dropped for a lit draw. Eight is exactly one sector; the field stays
     * at the 2 the combined path already sets, which is harmless. */
    "ldvpmv_in rf14,  5 ; nop", // normal x
    "ldvpmv_in rf15,  6 ; nop", // normal y
    "ldvpmv_in rf16,  7 ; nop", // normal z

    /* Alpha, constant 1.0. */
    "or rf17, 0x3f800000, 0x3f800000 ; nop", // a = 1.0
    /* Matrix multiply -- byte-for-byte identical to g_vertex_shader_assembly. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf7, rf7, r0 ; nop",

    "or recip, rf7, rf7 ; nop",
    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf18", // scale_p_y, not the shared scale_p
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values; the lighting tail (draw.c: modelview, normal matrix,
     * light) follows them, read from the eye-space block below on -- so these
     * two reads must stay between the matrix and the tail's first word. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf19",          // viewport z scale  (context->sz)   // not rf0: rf0-rf2 must keep the object position
    "nop ; fmul rf13, rf13, rf19 ; ldunifrf.rf20",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf20 ; nop",

    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",

    /* ---- EYE-SPACE LIGHTING. rf4..rf9 are all dead from here: rf4-rf7
     * held the clip position and rf8/rf9 the screen x/y, both already
     * written to the VPM above. ---- */
    "nop ; nop ; ldunif",                   // mv11
    "nop ; fmul rf4, rf0, r5 ; ldunif",      // mv12
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv13
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv14
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv21
    "nop ; fmul rf5, rf0, r5 ; ldunif",      // mv22
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv23
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv24
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv31
    "nop ; fmul rf6, rf0, r5 ; ldunif",      // mv32
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv33
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv34
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // it11
    "nop ; fmul rf7, rf14, r5 ; ldunif",      // it12
    "nop ; fmul r0, rf15, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it13
    "nop ; fmul r0, rf16, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it21
    "nop ; fmul rf8, rf14, r5 ; ldunif",      // it22
    "nop ; fmul r0, rf15, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it23
    "nop ; fmul r0, rf16, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it31
    "nop ; fmul rf9, rf14, r5 ; ldunif",      // it32
    "nop ; fmul r0, rf15, r5",
    "fadd rf9, rf9, r0 ; nop ; ldunif",      // it33
    "nop ; fmul r0, rf16, r5",
    "fadd rf9, rf9, r0 ; nop",
    /* Renormalise in eye space: |N_eye| is not the object-space |n|. */
    "nop ; fmul r0, rf7, rf7",
    "nop ; fmul r1, rf8, rf8",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf9",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop",
    "nop ; fmul rf7, rf7, r4",
    "nop ; fmul rf8, rf8, r4",
    "nop ; fmul rf9, rf9, r4",

    /* ---------------------------------------------------------------- LIGHTING
     * Eye space, one light, ambient + diffuse + specular.
     *
     * r4 IS FREE HERE. It carried 1/w from "or recip, rf7, rf7" up to the
     * "stvpmv 3, r4" above, and nothing reads that value again, so the SFU
     * lookups from there on -- the rsqrt that renormalised N above, and the
     * rsqrt and log/exp lookups below -- can use it without disturbing the
     * matrix core. The block
     * sits between the position stores and the colour stores for exactly that
     * reason.
     *
     * THE UNIFORM TAIL IS POSITIONAL -- ldunif carries no address. It is read
     * in this order and the CPU writes it in this order (draw.c's lit tail,
     * words 21..34): light position (3), shininess (1), diffuse product (3),
     * specular product (3), base colour (3), alpha (1) -- FOURTEEN words, and
     * fourteen instructions minimum: one signal field per instruction is a
     * hardware floor.
     *
     * Words 0..20 of the tail (modelview 12, normal matrix 9) are read in the
     * eye-space block above, right after z_scale/z_offset; nothing else may
     * read the stream in between, or every later word arrives one place off.
     *
     * Every operand pair keeps to at most TWO register-file reads, which is the
     * port limit; partial products live in the accumulators r0-r2.
     */

    /* Zero, made by subtracting rf3 from itself -- the idiom the screen-space
     * conversion above already uses. rf3 holds w_m (1.0, or the real w in the real-w
     * shapes), finite, so rf3 - rf3 is an exact zero and needs no constant. */
    "fsub rf22, rf3, rf3 ; nop",

    /* L = light_position_eye - vertex_position_eye. The light position is in
     * eye space already: GL transforms it by the modelview in force at
     * glLightfv(GL_POSITION) time, and light.c stores it so. */
    "nop ; nop ; ldunif",
    "fsub rf23, r5, rf4 ; nop ; ldunif",
    "fsub rf24, r5, rf5 ; nop ; ldunif",
    "fsub rf25, r5, rf6 ; fmul r0, rf23, rf23",

    /* |L|^2, then r4 = 1/|L|. THE NORMALIZE IS REQUIRED, not an option: the
     * light is positional (w != 0), so GL defines the direction per vertex as
     * normalize(P_light - P_vertex). A constant direction would flatten the
     * specular highlight to one value across a whole surface. */
    "nop ; fmul r1, rf24, rf24",
    "fadd r0, r0, r1 ; fmul r2, rf25, rf25",
    "fadd r0, r0, r2 ; nop",
    /* Magic-waddr SFU, never the ALU-op rsqrt spelling: the validator's
     * sfu_writes counter only inspects magic writes, so the ALU-op form's r4
     * latency is unchecked and a violation would assemble clean and fail on
     * hardware. This form ships in four fragment shaders. */
    "or rsqrt, r0, r0 ; nop",
    /* Exactly ONE instruction between the SFU write and the r4 read. V is
     * eye-space (0,0,1), a constant, so H = L + z needs no uniform and the
     * gap is a nop. */
    "nop ; nop",
    "nop ; fmul rf23, rf23, r4",
    "nop ; fmul rf24, rf24, r4",
    "nop ; fmul rf25, rf25, r4",

    /* H = Lhat + V, the half vector. V is the eye-space view direction
     * (0,0,1), constant: GL_LIGHT_MODEL_LOCAL_VIEWER is not implemented, so
     * the viewer is at infinity. */
    "or rf26, rf23, rf23 ; nop",
    "or rf27, rf24, rf24 ; nop",
    "fadd rf28, rf25, rf3 ; nop",

    "nop ; fmul r0, rf26, rf26",
    "nop ; fmul r1, rf27, rf27",
    "fadd r0, r0, r1 ; fmul r2, rf28, rf28",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop ; ldunif",                  // latency slot; r5 = shininess
    "nop ; fmul rf26, rf26, r4",
    "nop ; fmul rf27, rf27, r4",
    "nop ; fmul rf28, rf28, r4",

    /* N . Lhat, clamped at zero. N is the eye-space normal, renormalised
     * after the inverse-transpose multiply above -- always, so GL_NORMALIZE
     * is in effect whatever glEnable says (context.h, Normalize_State). */
    "nop ; fmul r0, rf7, rf23",
    "nop ; fmul r1, rf8, rf24",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf25",
    "fadd r0, r0, r2 ; nop",
    "fmax rf29, r0, rf22 ; nop",

    /* N . Hhat, clamped at zero. fmax and not a predicated write: the only
     * conditional register writes in this whole tree are a fragment-stage
     * setmsf, and there are zero examples of predication to copy. */
    "nop ; fmul r0, rf7, rf26",
    "nop ; fmul r1, rf8, rf27",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf28",
    "fadd r0, r0, r2 ; nop",
    /* Clamped to 2^-8 and NOT to zero, which the log below requires: log2(0) is
     * -inf, and shininess 0 would then give 0 * -inf = NaN where GL wants 1. At
     * 2^-8 the smallest representable result is 2^-8 raised to the shininess,
     * which is zero in eight bits for any exponent above 3, so nothing visible
     * changes and the NaN cannot arise. */
    "fmax rf30, r0, 0x3b800000 ; nop",

    /* (N.Hhat) ^ shininess = exp2(shininess * log2(N.Hhat)), for ANY shininess in
     * GL's [0,128] rather than the fixed exponent repeated squaring would give.
     * Both SFU forms are the magic-waddr spelling, as the fog shaders' `exp` is.
     *
     * The result STAYS IN r4 and is used from there by the specular multiplies
     * below -- no SFU lookup follows, so nothing disturbs it, and skipping the
     * move back to a register is what pays for the log and exp. */
    "or log, rf30, rf30 ; nop",
    "nop ; fmul r1, rf29, 0x43000000",   /* specular gate: N.L x 2^7 (log latency slot) */
    "nop ; fmul r0, r4, r5",
    "nop ; fmul r1, r1, 0x43000000",
    "nop ; fmul r1, r1, 0x43000000",
    "fmin r1, r1, 0x3f800000 ; nop",    /* step = min(N.L x 2^21, 1): 1 where N.L >= 2^-21, 0 where N.L <= 0 */
    "fsub r1, r1, 0x3f800000 ; nop",
    "nop ; fmul r1, r1, 0x43000000",    /* (step - 1) x 128 */
    "fadd r0, r0, r1 ; nop",            /* no highlight where N.L <= 0 (GL 1.1 2.13.1) */
    "or exp, r0, r0 ; nop",
    "nop ; nop",

    /* SEPARATE SPECULAR (GL_EXT_separate_specular_color). The primary colour
     * is base + diffuse_product * (N.L), the secondary specular_product *
     * (N.H)^s: GL 1.2 2.13.1 clamps each to [0,1] on its own, and the
     * fragment shader adds the secondary after the texture (3.9, the colour
     * sum). The tail is read in lit_textured's order, word for word, so the
     * CPU side writes the same uniforms.
     *
     * The secondary is kept in rf0-rf2, the object position, dead since the
     * eye-space multiply above, and goes out at 10-12, after the alpha. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf31, r5, rf29 ; ldunif",
    "nop ; fmul rf3, r5, rf29 ; ldunif",
    "nop ; fmul rf4, r5, rf29 ; ldunif",
    "nop ; fmul rf0, r5, r4 ; ldunif",
    "nop ; fmul rf1, r5, r4 ; ldunif",
    "nop ; fmul rf2, r5, r4 ; ldunif",
    "fadd rf31, rf31, r5 ; nop ; ldunif",
    "fadd rf3, rf3, r5 ; nop ; ldunif",
    "fadd rf4, rf4, r5 ; nop ; ldunif",
    "or rf17, r5, r5 ; nop",

    /* Both clamped against 1.0 in rf30, as in lit_textured (rf3 is the
     * green accumulator here). */
    "or rf30, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf14, rf31, rf30 ; nop",
    "fmin rf15, rf3,  rf30 ; nop",
    "fmin rf16, rf4,  rf30 ; nop",
    "fmin rf0, rf0, rf30 ; nop",
    "fmin rf1, rf1, rf30 ; nop",
    "fmin rf2, rf2, rf30 ; nop",

    "stvpmv 4, rf11 ; nop", // s
    "stvpmv 5, rf12 ; nop", // t
    "stvpmv 6, rf14 ; nop", // primary r
    "stvpmv 7, rf15 ; nop", // primary g
    "stvpmv 8, rf16 ; nop", // primary b
    "stvpmv 9, rf17 ; nop", // a
    "stvpmv 10, rf0 ; nop", // secondary r
    "stvpmv 11, rf1 ; nop", // secondary g
    "stvpmv 12, rf2 ; nop", // secondary b

    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/*
 * LIT, TEXTURED, with GL_COLOR_MATERIAL. lit_textured
 * plus the K1 half of light.c's fold: the vertex colour arrives as a fourth
 * attribute at VPM inputs 8..11 and each channel gains
 * C * (K1base + K1diff * N.L + K1spec * spec). With a mode that tracks nothing
 * every K1 is zero and this computes exactly what the host shader does.
 */
static const char* g_vertex_shader_lit_textured_colormaterial_assembly[] = {
    "or rf3, 0x3f800000, 0x3f800000 ; nop", // w_m = 1.0

    "nop ; nop ; ldunifrf.rf10", // scale_p

    /* Separate Y-axis screen-space scale -- rf18, since rf14-17 are
     * already taken by color r/g/b/a in this variant. */
    "nop ; nop ; ldunifrf.rf18", // scale_p_y

    "ldvpmv_in rf0,  0 ; nop", // x_m
    "ldvpmv_in rf1,  1 ; nop", // y_m
    "ldvpmv_in rf2,  2 ; nop", // z_m

    "ldvpmv_in rf11,  3 ; nop", // s
    "ldvpmv_in rf12,  4 ; nop", // t

    /* THE NORMAL, object space, in the registers that hold colour r/g/b,
     * for the same reason as in the untextured variant above: the
     * matrix-multiply section never touches them.
     *
     * VPM input words are 0-2 position + 3-4 s,t + 5-7 normal = EIGHT, one
     * word fewer than the smooth textured shader, the colour record being
     * dropped for a lit draw. Eight is exactly one sector; the field stays
     * at the 2 the combined path already sets, which is harmless. */
    "ldvpmv_in rf14,  5 ; nop", // normal x
    "ldvpmv_in rf15,  6 ; nop", // normal y
    "ldvpmv_in rf16,  7 ; nop", // normal z

    /* Alpha, constant 1.0. */
    "or rf17, 0x3f800000, 0x3f800000 ; nop", // a = 1.0
    /* Matrix multiply -- byte-for-byte identical to g_vertex_shader_assembly. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf7, rf7, r0 ; nop",

    "or recip, rf7, rf7 ; nop",
    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf18", // scale_p_y, not the shared scale_p
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values; the lighting tail (draw.c: modelview, normal matrix,
     * light) follows them, read from the eye-space block below on -- so these
     * two reads must stay between the matrix and the tail's first word. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf19",          // viewport z scale  (context->sz)   // not rf0: rf0-rf2 must keep the object position
    "nop ; fmul rf13, rf13, rf19 ; ldunifrf.rf20",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf20 ; nop",

    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",

    /* ---- EYE-SPACE LIGHTING. rf4..rf9 are all dead from here: rf4-rf7
     * held the clip position and rf8/rf9 the screen x/y, both already
     * written to the VPM above. ---- */
    "nop ; nop ; ldunif",                   // mv11
    "nop ; fmul rf4, rf0, r5 ; ldunif",      // mv12
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv13
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv14
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv21
    "nop ; fmul rf5, rf0, r5 ; ldunif",      // mv22
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv23
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv24
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv31
    "nop ; fmul rf6, rf0, r5 ; ldunif",      // mv32
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv33
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv34
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // it11
    "nop ; fmul rf7, rf14, r5 ; ldunif",      // it12
    "nop ; fmul r0, rf15, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it13
    "nop ; fmul r0, rf16, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it21
    "nop ; fmul rf8, rf14, r5 ; ldunif",      // it22
    "nop ; fmul r0, rf15, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it23
    "nop ; fmul r0, rf16, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it31
    "nop ; fmul rf9, rf14, r5 ; ldunif",      // it32
    "nop ; fmul r0, rf15, r5",
    "fadd rf9, rf9, r0 ; nop ; ldunif",      // it33
    "nop ; fmul r0, rf16, r5",
    "fadd rf9, rf9, r0 ; nop",
    /* Renormalise in eye space: |N_eye| is not the object-space |n|. */
    "nop ; fmul r0, rf7, rf7",
    "nop ; fmul r1, rf8, rf8",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf9",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop",
    "nop ; fmul rf7, rf7, r4",
    "nop ; fmul rf8, rf8, r4",
    "nop ; fmul rf9, rf9, r4",

    /* ---------------------------------------------------------------- LIGHTING
     * Eye space, one light, ambient + diffuse + specular.
     *
     * r4 IS FREE HERE. It carried 1/w from "or recip, rf7, rf7" up to the
     * "stvpmv 3, r4" above, and nothing reads that value again, so the SFU
     * lookups from there on -- the rsqrt that renormalised N above, and the
     * rsqrt and log/exp lookups below -- can use it without disturbing the
     * matrix core. The block
     * sits between the position stores and the colour stores for exactly that
     * reason.
     *
     * THE UNIFORM TAIL IS POSITIONAL -- ldunif carries no address. It is read
     * in this order and the CPU writes it in this order (draw.c's lit tail,
     * words 21..34): light position (3), shininess (1), diffuse product (3),
     * specular product (3), base colour (3), alpha (1) -- FOURTEEN words, and
     * fourteen instructions minimum: one signal field per instruction is a
     * hardware floor.
     *
     * Words 0..20 of the tail (modelview 12, normal matrix 9) are read in the
     * eye-space block above, right after z_scale/z_offset; nothing else may
     * read the stream in between, or every later word arrives one place off.
     *
     * Every operand pair keeps to at most TWO register-file reads, which is the
     * port limit; partial products live in the accumulators r0-r2.
     */

    /* Zero, made by subtracting rf3 from itself -- the idiom the screen-space
     * conversion above already uses. rf3 holds w_m (1.0, or the real w in the real-w
     * shapes), finite, so rf3 - rf3 is an exact zero and needs no constant. */
    "fsub rf22, rf3, rf3 ; nop",

    /* L = light_position_eye - vertex_position_eye. The light position is in
     * eye space already: GL transforms it by the modelview in force at
     * glLightfv(GL_POSITION) time, and light.c stores it so. */
    "nop ; nop ; ldunif",
    "fsub rf23, r5, rf4 ; nop ; ldunif",
    "fsub rf24, r5, rf5 ; nop ; ldunif",
    "fsub rf25, r5, rf6 ; fmul r0, rf23, rf23",

    /* |L|^2, then r4 = 1/|L|. THE NORMALIZE IS REQUIRED, not an option: the
     * light is positional (w != 0), so GL defines the direction per vertex as
     * normalize(P_light - P_vertex). A constant direction would flatten the
     * specular highlight to one value across a whole surface. */
    "nop ; fmul r1, rf24, rf24",
    "fadd r0, r0, r1 ; fmul r2, rf25, rf25",
    "fadd r0, r0, r2 ; nop",
    /* Magic-waddr SFU, never the ALU-op rsqrt spelling: the validator's
     * sfu_writes counter only inspects magic writes, so the ALU-op form's r4
     * latency is unchecked and a violation would assemble clean and fail on
     * hardware. This form ships in four fragment shaders. */
    "or rsqrt, r0, r0 ; nop",
    /* Exactly ONE instruction between the SFU write and the r4 read. V is
     * eye-space (0,0,1), a constant, so H = L + z needs no uniform and the
     * gap is a nop. */
    "nop ; nop",
    "nop ; fmul rf23, rf23, r4",
    "nop ; fmul rf24, rf24, r4",
    "nop ; fmul rf25, rf25, r4",

    /* H = Lhat + V, the half vector. V is the eye-space view direction
     * (0,0,1), constant: GL_LIGHT_MODEL_LOCAL_VIEWER is not implemented, so
     * the viewer is at infinity. */
    "or rf26, rf23, rf23 ; nop",
    "or rf27, rf24, rf24 ; nop",
    "fadd rf28, rf25, rf3 ; nop",

    "nop ; fmul r0, rf26, rf26",
    "nop ; fmul r1, rf27, rf27",
    "fadd r0, r0, r1 ; fmul r2, rf28, rf28",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop ; ldunif",                  // latency slot; r5 = shininess
    "nop ; fmul rf26, rf26, r4",
    "nop ; fmul rf27, rf27, r4",
    "nop ; fmul rf28, rf28, r4",

    /* N . Lhat, clamped at zero. N is the eye-space normal, renormalised
     * after the inverse-transpose multiply above -- always, so GL_NORMALIZE
     * is in effect whatever glEnable says (context.h, Normalize_State). */
    "nop ; fmul r0, rf7, rf23",
    "nop ; fmul r1, rf8, rf24",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf25",
    "fadd r0, r0, r2 ; nop",
    "fmax rf29, r0, rf22 ; nop",

    /* N . Hhat, clamped at zero. fmax and not a predicated write: the only
     * conditional register writes in this whole tree are a fragment-stage
     * setmsf, and there are zero examples of predication to copy. */
    "nop ; fmul r0, rf7, rf26",
    "nop ; fmul r1, rf8, rf27",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf28",
    "fadd r0, r0, r2 ; nop",
    /* Clamped to 2^-8 and NOT to zero, which the log below requires: log2(0) is
     * -inf, and shininess 0 would then give 0 * -inf = NaN where GL wants 1. At
     * 2^-8 the smallest representable result is 2^-8 raised to the shininess,
     * which is zero in eight bits for any exponent above 3, so nothing visible
     * changes and the NaN cannot arise. */
    "fmax rf30, r0, 0x3b800000 ; nop",

    /* (N.Hhat) ^ shininess = exp2(shininess * log2(N.Hhat)), for ANY shininess in
     * GL's [0,128] rather than the fixed exponent repeated squaring would give.
     * Both SFU forms are the magic-waddr spelling, as the fog shaders' `exp` is.
     *
     * The result STAYS IN r4 and is used from there by the specular multiplies
     * below -- no SFU lookup follows, so nothing disturbs it, and skipping the
     * move back to a register is what pays for the log and exp. */
    "or log, rf30, rf30 ; nop",
    "nop ; fmul r1, rf29, 0x43000000",   /* specular gate: N.L x 2^7 (log latency slot) */
    "nop ; fmul r0, r4, r5",
    "nop ; fmul r1, r1, 0x43000000",
    "nop ; fmul r1, r1, 0x43000000",
    "fmin r1, r1, 0x3f800000 ; nop",    /* step = min(N.L x 2^21, 1): 1 where N.L >= 2^-21, 0 where N.L <= 0 */
    "fsub r1, r1, 0x3f800000 ; nop",
    "nop ; fmul r1, r1, 0x43000000",    /* (step - 1) x 128 */
    "fadd r0, r0, r1 ; nop",            /* no highlight where N.L <= 0 (GL 1.1 2.13.1) */
    "or exp, r0, r0 ; nop",
    "nop ; nop",

    /* colour = base + diffuse_product * (N.L) + specular_product * (N.H)^shininess.
     * The products are folded on the CPU (light.c), so no light x material
     * multiply happens per vertex. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf31, r5, rf29 ; ldunif",
    "nop ; fmul rf3, r5, rf29 ; ldunif",
    "nop ; fmul rf4, r5, rf29 ; ldunif",
    "nop ; fmul r0, r5, r4 ; ldunif",
    "fadd rf31, rf31, r0 ; fmul r1, r5, r4 ; ldunif",
    "fadd rf3, rf3, r1 ; fmul r2, r5, r4 ; ldunif",
    "fadd rf4, rf4, r2 ; nop",
    "fadd rf31, rf31, r5 ; nop ; ldunif",
    "fadd rf3, rf3, r5 ; nop ; ldunif",
    "fadd rf4, rf4, r5 ; nop ; ldunif",
    "or rf17, r5, r5 ; nop",
    /* ---- GL_COLOR_MATERIAL: the K1 half of the folded terms ---- */
    "ldvpmv_in rf5, 8 ; nop",
    "ldvpmv_in rf6, 9 ; nop",
    "ldvpmv_in rf7, 10 ; nop",
    "ldvpmv_in rf8, 11 ; nop",
    /* k per channel: base + diffuse*N.L + specular*spec. The tail is
     * grouped by channel, so each group is three consecutive words. */
    "nop ; nop ; ldunif",
    "or rf0, r5, r5 ; nop ; ldunif",
    "nop ; fmul r0, r5, rf29 ; ldunif",
    "nop ; fmul r1, r5, r4 ; ldunif",
    "fadd r0, r0, r1 ; nop",
    "fadd rf0, rf0, r0 ; nop",
    "or rf1, r5, r5 ; nop ; ldunif",
    "nop ; fmul r0, r5, rf29 ; ldunif",
    "nop ; fmul r1, r5, r4 ; ldunif",
    "fadd r0, r0, r1 ; nop",
    "fadd rf1, rf1, r0 ; nop",
    "or rf2, r5, r5 ; nop ; ldunif",
    "nop ; fmul r0, r5, rf29 ; ldunif",
    "nop ; fmul r1, r5, r4 ; ldunif",
    "fadd r0, r0, r1 ; nop",
    "fadd rf2, rf2, r0 ; nop",
    /* accumulate C * k, and the alpha scale still sitting in r5 */
    "nop ; fmul r0, rf0, rf5",
    "nop ; fmul r1, rf1, rf6",
    "nop ; fmul r2, rf2, rf7",
    "fadd rf31, rf31, r0 ; nop",
    "fadd rf3, rf3, r1 ; fmul r0, r5, rf8",
    "fadd rf4, rf4, r2 ; nop",
    "fadd rf17, rf17, r0 ; nop",

    /* GL clamps the final vertex colour to [0,1]. Only the upper clamp is
     * needed: every term above is non-negative, the two dot products having
     * been clamped at zero already.
     *
     * 1.0 IS REMATERIALISED HERE, and not taken from rf3 the way the untextured
     * twin does it. This variant reuses rf3 as its GREEN accumulator above --
     * legal, w_m being dead by then -- so clamping against rf3 would clamp
     * every channel against green. rf30 is dead after the log above. */
    "or rf30, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf14, rf31, rf30 ; nop",
    "fmin rf15, rf3,  rf30 ; nop",
    "fmin rf16, rf4,  rf30 ; nop",

    "stvpmv 4, rf11 ; nop", // s
    "stvpmv 5, rf12 ; nop", // t
    "stvpmv 6, rf14 ; nop", // lit colour r
    "stvpmv 7, rf15 ; nop", // lit colour g
    "stvpmv 8, rf16 ; nop", // lit colour b
    "stvpmv 9, rf17 ; nop", // a = 1.0

    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};


/*
 * LIT, MULTITEXTURED. g_vertex_shader_lit_textured_assembly plus unit 1's
 * texcoord pair, which is why it is derived from that rather than from
 * g_vertex_shader_multitexture_assembly: the lighting block is 106 of these
 * instructions and copying four is cheaper than splicing it.
 *
 * INPUTS  0,1,2 position | 3,4 unit 0 s,t | 5,6 unit 1 s,t | 7,8,9 normal
 * OUTPUTS 0..3 position  | 4,5 unit 0 s,t | 6,7 unit 1 s,t | 8..11 lit colour
 *
 * Ten input words, so draw.c gives this shape TWO VPM input sectors.
 *
 * Unit 1's pair is read into rf21 and written out immediately, twice, rather
 * than held: rf21 is the only register this shader leaves unused, and every
 * register that falls dead after the position output is written before it.
 */
static const char* g_vertex_shader_lit_multitexture_assembly[] = {
    "or rf3, 0x3f800000, 0x3f800000 ; nop", // w_m = 1.0

    "nop ; nop ; ldunifrf.rf10", // scale_p

    /* Separate Y-axis screen-space scale -- rf18, since rf14-17 are
     * already taken by color r/g/b/a in this variant. */
    "nop ; nop ; ldunifrf.rf18", // scale_p_y

    "ldvpmv_in rf0,  0 ; nop", // x_m
    "ldvpmv_in rf1,  1 ; nop", // y_m
    "ldvpmv_in rf2,  2 ; nop", // z_m

    "ldvpmv_in rf11,  3 ; nop", // s
    "ldvpmv_in rf12,  4 ; nop",
    /* THE NORMAL, object space, in the registers that hold colour r/g/b
     * in the untextured variant: the matrix-multiply section never
     * touches them. Input words: 0-2 position, 3-6 both units' s,t,
     * 7-9 normal = TEN, two sectors (draw.c). */
    "ldvpmv_in rf14,  7 ; nop", // normal x
    "ldvpmv_in rf15,  8 ; nop", // normal y
    "ldvpmv_in rf16,  9 ; nop", // normal z

    /* UNIT 1's s,t, out through rf21, the one register this shader leaves
     * free. Input and output rows are SHARED (no separate-blocks flag), so
     * each row is read before it is written: the normal above, then t
     * (row 6) out to 7, then s (row 5) out to 6. */
    "ldvpmv_in rf21,  6 ; nop",
    "stvpmv 7, rf21 ; nop", // t
    "ldvpmv_in rf21,  5 ; nop",
    "stvpmv 6, rf21 ; nop", // s

    /* Alpha, constant 1.0. */
    "or rf17, 0x3f800000, 0x3f800000 ; nop", // a = 1.0
    /* Matrix multiply -- byte-for-byte identical to g_vertex_shader_assembly. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf7, rf7, r0 ; nop",

    "or recip, rf7, rf7 ; nop",
    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf18", // scale_p_y, not the shared scale_p
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values; the lighting tail (draw.c: modelview, normal matrix,
     * light) follows them, read from the eye-space block below on -- so these
     * two reads must stay between the matrix and the tail's first word. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf19",          // viewport z scale  (context->sz)   // not rf0: rf0-rf2 must keep the object position
    "nop ; fmul rf13, rf13, rf19 ; ldunifrf.rf20",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf20 ; nop",

    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",

    /* ---- EYE-SPACE LIGHTING. rf4..rf9 are all dead from here: rf4-rf7
     * held the clip position and rf8/rf9 the screen x/y, both already
     * written to the VPM above. ---- */
    "nop ; nop ; ldunif",                   // mv11
    "nop ; fmul rf4, rf0, r5 ; ldunif",      // mv12
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv13
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv14
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv21
    "nop ; fmul rf5, rf0, r5 ; ldunif",      // mv22
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv23
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv24
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv31
    "nop ; fmul rf6, rf0, r5 ; ldunif",      // mv32
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv33
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv34
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // it11
    "nop ; fmul rf7, rf14, r5 ; ldunif",      // it12
    "nop ; fmul r0, rf15, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it13
    "nop ; fmul r0, rf16, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it21
    "nop ; fmul rf8, rf14, r5 ; ldunif",      // it22
    "nop ; fmul r0, rf15, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it23
    "nop ; fmul r0, rf16, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it31
    "nop ; fmul rf9, rf14, r5 ; ldunif",      // it32
    "nop ; fmul r0, rf15, r5",
    "fadd rf9, rf9, r0 ; nop ; ldunif",      // it33
    "nop ; fmul r0, rf16, r5",
    "fadd rf9, rf9, r0 ; nop",
    /* Renormalise in eye space: |N_eye| is not the object-space |n|. */
    "nop ; fmul r0, rf7, rf7",
    "nop ; fmul r1, rf8, rf8",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf9",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop",
    "nop ; fmul rf7, rf7, r4",
    "nop ; fmul rf8, rf8, r4",
    "nop ; fmul rf9, rf9, r4",

    /* ---------------------------------------------------------------- LIGHTING
     * Eye space, one light, ambient + diffuse + specular.
     *
     * r4 IS FREE HERE. It carried 1/w from "or recip, rf7, rf7" up to the
     * "stvpmv 3, r4" above, and nothing reads that value again, so the SFU
     * lookups from there on -- the rsqrt that renormalised N above, and the
     * rsqrt and log/exp lookups below -- can use it without disturbing the
     * matrix core. The block
     * sits between the position stores and the colour stores for exactly that
     * reason.
     *
     * THE UNIFORM TAIL IS POSITIONAL -- ldunif carries no address. It is read
     * in this order and the CPU writes it in this order (draw.c's lit tail,
     * words 21..34): light position (3), shininess (1), diffuse product (3),
     * specular product (3), base colour (3), alpha (1) -- FOURTEEN words, and
     * fourteen instructions minimum: one signal field per instruction is a
     * hardware floor.
     *
     * Words 0..20 of the tail (modelview 12, normal matrix 9) are read in the
     * eye-space block above, right after z_scale/z_offset; nothing else may
     * read the stream in between, or every later word arrives one place off.
     *
     * Every operand pair keeps to at most TWO register-file reads, which is the
     * port limit; partial products live in the accumulators r0-r2.
     */

    /* Zero, made by subtracting rf3 from itself -- the idiom the screen-space
     * conversion above already uses. rf3 holds w_m (1.0, or the real w in the real-w
     * shapes), finite, so rf3 - rf3 is an exact zero and needs no constant. */
    "fsub rf22, rf3, rf3 ; nop",

    /* L = light_position_eye - vertex_position_eye. The light position is in
     * eye space already: GL transforms it by the modelview in force at
     * glLightfv(GL_POSITION) time, and light.c stores it so. */
    "nop ; nop ; ldunif",
    "fsub rf23, r5, rf4 ; nop ; ldunif",
    "fsub rf24, r5, rf5 ; nop ; ldunif",
    "fsub rf25, r5, rf6 ; fmul r0, rf23, rf23",

    /* |L|^2, then r4 = 1/|L|. THE NORMALIZE IS REQUIRED, not an option: the
     * light is positional (w != 0), so GL defines the direction per vertex as
     * normalize(P_light - P_vertex). A constant direction would flatten the
     * specular highlight to one value across a whole surface. */
    "nop ; fmul r1, rf24, rf24",
    "fadd r0, r0, r1 ; fmul r2, rf25, rf25",
    "fadd r0, r0, r2 ; nop",
    /* Magic-waddr SFU, never the ALU-op rsqrt spelling: the validator's
     * sfu_writes counter only inspects magic writes, so the ALU-op form's r4
     * latency is unchecked and a violation would assemble clean and fail on
     * hardware. This form ships in four fragment shaders. */
    "or rsqrt, r0, r0 ; nop",
    /* Exactly ONE instruction between the SFU write and the r4 read. V is
     * eye-space (0,0,1), a constant, so H = L + z needs no uniform and the
     * gap is a nop. */
    "nop ; nop",
    "nop ; fmul rf23, rf23, r4",
    "nop ; fmul rf24, rf24, r4",
    "nop ; fmul rf25, rf25, r4",

    /* H = Lhat + V, the half vector. V is the eye-space view direction
     * (0,0,1), constant: GL_LIGHT_MODEL_LOCAL_VIEWER is not implemented, so
     * the viewer is at infinity. */
    "or rf26, rf23, rf23 ; nop",
    "or rf27, rf24, rf24 ; nop",
    "fadd rf28, rf25, rf3 ; nop",

    "nop ; fmul r0, rf26, rf26",
    "nop ; fmul r1, rf27, rf27",
    "fadd r0, r0, r1 ; fmul r2, rf28, rf28",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop ; ldunif",                  // latency slot; r5 = shininess
    "nop ; fmul rf26, rf26, r4",
    "nop ; fmul rf27, rf27, r4",
    "nop ; fmul rf28, rf28, r4",

    /* N . Lhat, clamped at zero. N is the eye-space normal, renormalised
     * after the inverse-transpose multiply above -- always, so GL_NORMALIZE
     * is in effect whatever glEnable says (context.h, Normalize_State). */
    "nop ; fmul r0, rf7, rf23",
    "nop ; fmul r1, rf8, rf24",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf25",
    "fadd r0, r0, r2 ; nop",
    "fmax rf29, r0, rf22 ; nop",

    /* N . Hhat, clamped at zero. fmax and not a predicated write: the only
     * conditional register writes in this whole tree are a fragment-stage
     * setmsf, and there are zero examples of predication to copy. */
    "nop ; fmul r0, rf7, rf26",
    "nop ; fmul r1, rf8, rf27",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf28",
    "fadd r0, r0, r2 ; nop",
    /* Clamped to 2^-8 and NOT to zero, which the log below requires: log2(0) is
     * -inf, and shininess 0 would then give 0 * -inf = NaN where GL wants 1. At
     * 2^-8 the smallest representable result is 2^-8 raised to the shininess,
     * which is zero in eight bits for any exponent above 3, so nothing visible
     * changes and the NaN cannot arise. */
    "fmax rf30, r0, 0x3b800000 ; nop",

    /* (N.Hhat) ^ shininess = exp2(shininess * log2(N.Hhat)), for ANY shininess in
     * GL's [0,128] rather than the fixed exponent repeated squaring would give.
     * Both SFU forms are the magic-waddr spelling, as the fog shaders' `exp` is.
     *
     * The result STAYS IN r4 and is used from there by the specular multiplies
     * below -- no SFU lookup follows, so nothing disturbs it, and skipping the
     * move back to a register is what pays for the log and exp. */
    "or log, rf30, rf30 ; nop",
    "nop ; fmul r1, rf29, 0x43000000",   /* specular gate: N.L x 2^7 (log latency slot) */
    "nop ; fmul r0, r4, r5",
    "nop ; fmul r1, r1, 0x43000000",
    "nop ; fmul r1, r1, 0x43000000",
    "fmin r1, r1, 0x3f800000 ; nop",    /* step = min(N.L x 2^21, 1): 1 where N.L >= 2^-21, 0 where N.L <= 0 */
    "fsub r1, r1, 0x3f800000 ; nop",
    "nop ; fmul r1, r1, 0x43000000",    /* (step - 1) x 128 */
    "fadd r0, r0, r1 ; nop",            /* no highlight where N.L <= 0 (GL 1.1 2.13.1) */
    "or exp, r0, r0 ; nop",
    "nop ; nop",

    /* colour = base + diffuse_product * (N.L) + specular_product * (N.H)^shininess.
     * The products are folded on the CPU (light.c), so no light x material
     * multiply happens per vertex. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf31, r5, rf29 ; ldunif",
    "nop ; fmul rf3, r5, rf29 ; ldunif",
    "nop ; fmul rf4, r5, rf29 ; ldunif",
    "nop ; fmul r0, r5, r4 ; ldunif",
    "fadd rf31, rf31, r0 ; fmul r1, r5, r4 ; ldunif",
    "fadd rf3, rf3, r1 ; fmul r2, r5, r4 ; ldunif",
    "fadd rf4, rf4, r2 ; nop",
    "fadd rf31, rf31, r5 ; nop ; ldunif",
    "fadd rf3, rf3, r5 ; nop ; ldunif",
    "fadd rf4, rf4, r5 ; nop ; ldunif",
    "or rf17, r5, r5 ; nop",

    /* GL clamps the final vertex colour to [0,1]. Only the upper clamp is
     * needed: every term above is non-negative, the two dot products having
     * been clamped at zero already.
     *
     * 1.0 IS REMATERIALISED HERE, and not taken from rf3 the way the untextured
     * twin does it. This variant reuses rf3 as its GREEN accumulator above --
     * legal, w_m being dead by then -- so clamping against rf3 would clamp
     * every channel against green. rf30 is dead after the log above. */
    "or rf30, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf14, rf31, rf30 ; nop",
    "fmin rf15, rf3,  rf30 ; nop",
    "fmin rf16, rf4,  rf30 ; nop",

    "stvpmv 4, rf11 ; nop", // s
    "stvpmv 5, rf12 ; nop", // t
    "stvpmv 8, rf14 ; nop", // lit colour r
    "stvpmv 9, rf15 ; nop", // lit colour g
    "stvpmv 10, rf16 ; nop", // lit colour b
    "stvpmv 11, rf17 ; nop", // a = 1.0

    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/*
 * LIT, MULTITEXTURED, with GL_COLOR_MATERIAL. lit_multitexture
 * plus the K1 half of light.c's fold: the vertex colour arrives as a fourth
 * attribute at VPM inputs 10..13 and each channel gains
 * C * (K1base + K1diff * N.L + K1spec * spec). With a mode that tracks nothing
 * every K1 is zero and this computes exactly what the host shader does.
 */
static const char* g_vertex_shader_lit_multitexture_colormaterial_assembly[] = {
    "or rf3, 0x3f800000, 0x3f800000 ; nop", // w_m = 1.0

    "nop ; nop ; ldunifrf.rf10", // scale_p

    /* Separate Y-axis screen-space scale -- rf18, since rf14-17 are
     * already taken by color r/g/b/a in this variant. */
    "nop ; nop ; ldunifrf.rf18", // scale_p_y

    "ldvpmv_in rf0,  0 ; nop", // x_m
    "ldvpmv_in rf1,  1 ; nop", // y_m
    "ldvpmv_in rf2,  2 ; nop", // z_m

    "ldvpmv_in rf11,  3 ; nop", // s
    "ldvpmv_in rf12,  4 ; nop",
    /* THE NORMAL, object space, in the registers that hold colour r/g/b
     * in the untextured variant: the matrix-multiply section never
     * touches them. Input words: 0-2 position, 3-6 both units' s,t,
     * 7-9 normal = TEN, two sectors (draw.c). */
    "ldvpmv_in rf14,  7 ; nop", // normal x
    "ldvpmv_in rf15,  8 ; nop", // normal y
    "ldvpmv_in rf16,  9 ; nop", // normal z

    /* UNIT 1's s,t, out through rf21, the one register this shader leaves
     * free. Input and output rows are SHARED (no separate-blocks flag), so
     * each row is read before it is written: the normal above, then t
     * (row 6) out to 7, then s (row 5) out to 6. */
    "ldvpmv_in rf21,  6 ; nop",
    "stvpmv 7, rf21 ; nop", // t
    "ldvpmv_in rf21,  5 ; nop",
    "stvpmv 6, rf21 ; nop", // s

    /* Alpha, constant 1.0. */
    "or rf17, 0x3f800000, 0x3f800000 ; nop", // a = 1.0
    /* Matrix multiply -- byte-for-byte identical to g_vertex_shader_assembly. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf7, rf7, r0 ; nop",

    "or recip, rf7, rf7 ; nop",
    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf18", // scale_p_y, not the shared scale_p
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values; the lighting tail (draw.c: modelview, normal matrix,
     * light) follows them, read from the eye-space block below on -- so these
     * two reads must stay between the matrix and the tail's first word. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf19",          // viewport z scale  (context->sz)   // not rf0: rf0-rf2 must keep the object position
    "nop ; fmul rf13, rf13, rf19 ; ldunifrf.rf20",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf20 ; nop",

    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",

    /* ---- EYE-SPACE LIGHTING. rf4..rf9 are all dead from here: rf4-rf7
     * held the clip position and rf8/rf9 the screen x/y, both already
     * written to the VPM above. ---- */
    "nop ; nop ; ldunif",                   // mv11
    "nop ; fmul rf4, rf0, r5 ; ldunif",      // mv12
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv13
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv14
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv21
    "nop ; fmul rf5, rf0, r5 ; ldunif",      // mv22
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv23
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv24
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv31
    "nop ; fmul rf6, rf0, r5 ; ldunif",      // mv32
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv33
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv34
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // it11
    "nop ; fmul rf7, rf14, r5 ; ldunif",      // it12
    "nop ; fmul r0, rf15, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it13
    "nop ; fmul r0, rf16, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it21
    "nop ; fmul rf8, rf14, r5 ; ldunif",      // it22
    "nop ; fmul r0, rf15, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it23
    "nop ; fmul r0, rf16, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it31
    "nop ; fmul rf9, rf14, r5 ; ldunif",      // it32
    "nop ; fmul r0, rf15, r5",
    "fadd rf9, rf9, r0 ; nop ; ldunif",      // it33
    "nop ; fmul r0, rf16, r5",
    "fadd rf9, rf9, r0 ; nop",
    /* Renormalise in eye space: |N_eye| is not the object-space |n|. */
    "nop ; fmul r0, rf7, rf7",
    "nop ; fmul r1, rf8, rf8",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf9",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop",
    "nop ; fmul rf7, rf7, r4",
    "nop ; fmul rf8, rf8, r4",
    "nop ; fmul rf9, rf9, r4",

    /* ---------------------------------------------------------------- LIGHTING
     * Eye space, one light, ambient + diffuse + specular.
     *
     * r4 IS FREE HERE. It carried 1/w from "or recip, rf7, rf7" up to the
     * "stvpmv 3, r4" above, and nothing reads that value again, so the SFU
     * lookups from there on -- the rsqrt that renormalised N above, and the
     * rsqrt and log/exp lookups below -- can use it without disturbing the
     * matrix core. The block
     * sits between the position stores and the colour stores for exactly that
     * reason.
     *
     * THE UNIFORM TAIL IS POSITIONAL -- ldunif carries no address. It is read
     * in this order and the CPU writes it in this order (draw.c's lit tail,
     * words 21..34): light position (3), shininess (1), diffuse product (3),
     * specular product (3), base colour (3), alpha (1) -- FOURTEEN words, and
     * fourteen instructions minimum: one signal field per instruction is a
     * hardware floor.
     *
     * Words 0..20 of the tail (modelview 12, normal matrix 9) are read in the
     * eye-space block above, right after z_scale/z_offset; nothing else may
     * read the stream in between, or every later word arrives one place off.
     *
     * Every operand pair keeps to at most TWO register-file reads, which is the
     * port limit; partial products live in the accumulators r0-r2.
     */

    /* Zero, made by subtracting rf3 from itself -- the idiom the screen-space
     * conversion above already uses. rf3 holds w_m (1.0, or the real w in the real-w
     * shapes), finite, so rf3 - rf3 is an exact zero and needs no constant. */
    "fsub rf22, rf3, rf3 ; nop",

    /* L = light_position_eye - vertex_position_eye. The light position is in
     * eye space already: GL transforms it by the modelview in force at
     * glLightfv(GL_POSITION) time, and light.c stores it so. */
    "nop ; nop ; ldunif",
    "fsub rf23, r5, rf4 ; nop ; ldunif",
    "fsub rf24, r5, rf5 ; nop ; ldunif",
    "fsub rf25, r5, rf6 ; fmul r0, rf23, rf23",

    /* |L|^2, then r4 = 1/|L|. THE NORMALIZE IS REQUIRED, not an option: the
     * light is positional (w != 0), so GL defines the direction per vertex as
     * normalize(P_light - P_vertex). A constant direction would flatten the
     * specular highlight to one value across a whole surface. */
    "nop ; fmul r1, rf24, rf24",
    "fadd r0, r0, r1 ; fmul r2, rf25, rf25",
    "fadd r0, r0, r2 ; nop",
    /* Magic-waddr SFU, never the ALU-op rsqrt spelling: the validator's
     * sfu_writes counter only inspects magic writes, so the ALU-op form's r4
     * latency is unchecked and a violation would assemble clean and fail on
     * hardware. This form ships in four fragment shaders. */
    "or rsqrt, r0, r0 ; nop",
    /* Exactly ONE instruction between the SFU write and the r4 read. V is
     * eye-space (0,0,1), a constant, so H = L + z needs no uniform and the
     * gap is a nop. */
    "nop ; nop",
    "nop ; fmul rf23, rf23, r4",
    "nop ; fmul rf24, rf24, r4",
    "nop ; fmul rf25, rf25, r4",

    /* H = Lhat + V, the half vector. V is the eye-space view direction
     * (0,0,1), constant: GL_LIGHT_MODEL_LOCAL_VIEWER is not implemented, so
     * the viewer is at infinity. */
    "or rf26, rf23, rf23 ; nop",
    "or rf27, rf24, rf24 ; nop",
    "fadd rf28, rf25, rf3 ; nop",

    "nop ; fmul r0, rf26, rf26",
    "nop ; fmul r1, rf27, rf27",
    "fadd r0, r0, r1 ; fmul r2, rf28, rf28",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop ; ldunif",                  // latency slot; r5 = shininess
    "nop ; fmul rf26, rf26, r4",
    "nop ; fmul rf27, rf27, r4",
    "nop ; fmul rf28, rf28, r4",

    /* N . Lhat, clamped at zero. N is the eye-space normal, renormalised
     * after the inverse-transpose multiply above -- always, so GL_NORMALIZE
     * is in effect whatever glEnable says (context.h, Normalize_State). */
    "nop ; fmul r0, rf7, rf23",
    "nop ; fmul r1, rf8, rf24",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf25",
    "fadd r0, r0, r2 ; nop",
    "fmax rf29, r0, rf22 ; nop",

    /* N . Hhat, clamped at zero. fmax and not a predicated write: the only
     * conditional register writes in this whole tree are a fragment-stage
     * setmsf, and there are zero examples of predication to copy. */
    "nop ; fmul r0, rf7, rf26",
    "nop ; fmul r1, rf8, rf27",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf28",
    "fadd r0, r0, r2 ; nop",
    /* Clamped to 2^-8 and NOT to zero, which the log below requires: log2(0) is
     * -inf, and shininess 0 would then give 0 * -inf = NaN where GL wants 1. At
     * 2^-8 the smallest representable result is 2^-8 raised to the shininess,
     * which is zero in eight bits for any exponent above 3, so nothing visible
     * changes and the NaN cannot arise. */
    "fmax rf30, r0, 0x3b800000 ; nop",

    /* (N.Hhat) ^ shininess = exp2(shininess * log2(N.Hhat)), for ANY shininess in
     * GL's [0,128] rather than the fixed exponent repeated squaring would give.
     * Both SFU forms are the magic-waddr spelling, as the fog shaders' `exp` is.
     *
     * The result STAYS IN r4 and is used from there by the specular multiplies
     * below -- no SFU lookup follows, so nothing disturbs it, and skipping the
     * move back to a register is what pays for the log and exp. */
    "or log, rf30, rf30 ; nop",
    "nop ; fmul r1, rf29, 0x43000000",   /* specular gate: N.L x 2^7 (log latency slot) */
    "nop ; fmul r0, r4, r5",
    "nop ; fmul r1, r1, 0x43000000",
    "nop ; fmul r1, r1, 0x43000000",
    "fmin r1, r1, 0x3f800000 ; nop",    /* step = min(N.L x 2^21, 1): 1 where N.L >= 2^-21, 0 where N.L <= 0 */
    "fsub r1, r1, 0x3f800000 ; nop",
    "nop ; fmul r1, r1, 0x43000000",    /* (step - 1) x 128 */
    "fadd r0, r0, r1 ; nop",            /* no highlight where N.L <= 0 (GL 1.1 2.13.1) */
    "or exp, r0, r0 ; nop",
    "nop ; nop",

    /* colour = base + diffuse_product * (N.L) + specular_product * (N.H)^shininess.
     * The products are folded on the CPU (light.c), so no light x material
     * multiply happens per vertex. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf31, r5, rf29 ; ldunif",
    "nop ; fmul rf3, r5, rf29 ; ldunif",
    "nop ; fmul rf4, r5, rf29 ; ldunif",
    "nop ; fmul r0, r5, r4 ; ldunif",
    "fadd rf31, rf31, r0 ; fmul r1, r5, r4 ; ldunif",
    "fadd rf3, rf3, r1 ; fmul r2, r5, r4 ; ldunif",
    "fadd rf4, rf4, r2 ; nop",
    "fadd rf31, rf31, r5 ; nop ; ldunif",
    "fadd rf3, rf3, r5 ; nop ; ldunif",
    "fadd rf4, rf4, r5 ; nop ; ldunif",
    "or rf17, r5, r5 ; nop",
    /* ---- GL_COLOR_MATERIAL: the K1 half of the folded terms ---- */
    "ldvpmv_in rf5, 10 ; nop",
    "ldvpmv_in rf6, 11 ; nop",
    "ldvpmv_in rf7, 12 ; nop",
    "ldvpmv_in rf8, 13 ; nop",
    /* k per channel: base + diffuse*N.L + specular*spec. The tail is
     * grouped by channel, so each group is three consecutive words. */
    "nop ; nop ; ldunif",
    "or rf0, r5, r5 ; nop ; ldunif",
    "nop ; fmul r0, r5, rf29 ; ldunif",
    "nop ; fmul r1, r5, r4 ; ldunif",
    "fadd r0, r0, r1 ; nop",
    "fadd rf0, rf0, r0 ; nop",
    "or rf1, r5, r5 ; nop ; ldunif",
    "nop ; fmul r0, r5, rf29 ; ldunif",
    "nop ; fmul r1, r5, r4 ; ldunif",
    "fadd r0, r0, r1 ; nop",
    "fadd rf1, rf1, r0 ; nop",
    "or rf2, r5, r5 ; nop ; ldunif",
    "nop ; fmul r0, r5, rf29 ; ldunif",
    "nop ; fmul r1, r5, r4 ; ldunif",
    "fadd r0, r0, r1 ; nop",
    "fadd rf2, rf2, r0 ; nop",
    /* accumulate C * k, and the alpha scale still sitting in r5 */
    "nop ; fmul r0, rf0, rf5",
    "nop ; fmul r1, rf1, rf6",
    "nop ; fmul r2, rf2, rf7",
    "fadd rf31, rf31, r0 ; nop",
    "fadd rf3, rf3, r1 ; fmul r0, r5, rf8",
    "fadd rf4, rf4, r2 ; nop",
    "fadd rf17, rf17, r0 ; nop",

    /* GL clamps the final vertex colour to [0,1]. Only the upper clamp is
     * needed: every term above is non-negative, the two dot products having
     * been clamped at zero already.
     *
     * 1.0 IS REMATERIALISED HERE, and not taken from rf3 the way the untextured
     * twin does it. This variant reuses rf3 as its GREEN accumulator above --
     * legal, w_m being dead by then -- so clamping against rf3 would clamp
     * every channel against green. rf30 is dead after the log above. */
    "or rf30, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf14, rf31, rf30 ; nop",
    "fmin rf15, rf3,  rf30 ; nop",
    "fmin rf16, rf4,  rf30 ; nop",

    "stvpmv 4, rf11 ; nop", // s
    "stvpmv 5, rf12 ; nop", // t
    "stvpmv 8, rf14 ; nop", // lit colour r
    "stvpmv 9, rf15 ; nop", // lit colour g
    "stvpmv 10, rf16 ; nop", // lit colour b
    "stvpmv 11, rf17 ; nop", // a = 1.0

    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};



/*
 * LIT, TEXTURED, REAL PER-VERTEX W. g_vertex_shader_lit_textured_assembly with
 * three differences and nothing else: w is read from VPM index 3 rather than set
 * to 1.0, every later input index shifts by one because draw.c widens the
 * position record to four components for needs_real_w, and the half-vector's
 * +1.0 is a small immediate because rf3 holds that w.
 *
 * The shape it serves is the only one it can: real_w_combined requires
 * `combined` or `smooth_alphatest`, and BOTH of those require textured and
 * exclude multitextured -- so one shader covers every lit real-w draw, and the
 * vex selector testing multitextured first costs nothing. No fragment shader is
 * needed; that stage only sees interpolated varyings.
 */
static const char* g_vertex_shader_lit_realw_assembly[] = {
    "ldvpmv_in rf3, 3 ; nop",   // the REAL per-vertex w, where lit_textured had 1.0

    "nop ; nop ; ldunifrf.rf10", // scale_p

    /* Separate Y-axis screen-space scale -- rf18, since rf14-17 are
     * already taken by color r/g/b/a in this variant. */
    "nop ; nop ; ldunifrf.rf18", // scale_p_y

    "ldvpmv_in rf0,  0 ; nop", // x_m
    "ldvpmv_in rf1,  1 ; nop", // y_m
    "ldvpmv_in rf2,  2 ; nop", // z_m

    "ldvpmv_in rf11,  4 ; nop", // s
    "ldvpmv_in rf12,  5 ; nop", // t

    /* THE NORMAL, object space, in the registers that hold colour r/g/b,
     * for the same reason as in the untextured variant above: the
     * matrix-multiply section never touches them.
     *
     * VPM input words are 0-2 position + 3-4 s,t + 5-7 normal = EIGHT, one
     * word fewer than the smooth textured shader, the colour record being
     * dropped for a lit draw. Eight is exactly one sector; the field stays
     * at the 2 the combined path already sets, which is harmless. */
    "ldvpmv_in rf14,  6 ; nop", // normal x
    "ldvpmv_in rf15,  7 ; nop", // normal y
    "ldvpmv_in rf16,  8 ; nop", // normal z

    /* Alpha, constant 1.0. */
    "or rf17, 0x3f800000, 0x3f800000 ; nop", // a = 1.0
    /* Matrix multiply -- byte-for-byte identical to g_vertex_shader_assembly. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf7, rf7, r0 ; nop",

    "or recip, rf7, rf7 ; nop",
    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf18", // scale_p_y, not the shared scale_p
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values; the lighting tail (draw.c: modelview, normal matrix,
     * light) follows them, read from the eye-space block below on -- so these
     * two reads must stay between the matrix and the tail's first word. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf19",          // viewport z scale  (context->sz)   // not rf0: rf0-rf2 must keep the object position
    "nop ; fmul rf13, rf13, rf19 ; ldunifrf.rf20",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf20 ; nop",

    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",

    /* ---- EYE-SPACE LIGHTING. rf4..rf9 are all dead from here: rf4-rf7
     * held the clip position and rf8/rf9 the screen x/y, both already
     * written to the VPM above. ---- */
    "nop ; nop ; ldunif",                   // mv11
    "nop ; fmul rf4, rf0, r5 ; ldunif",      // mv12
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv13
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv14
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv21
    "nop ; fmul rf5, rf0, r5 ; ldunif",      // mv22
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv23
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv24
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv31
    "nop ; fmul rf6, rf0, r5 ; ldunif",      // mv32
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv33
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv34
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // it11
    "nop ; fmul rf7, rf14, r5 ; ldunif",      // it12
    "nop ; fmul r0, rf15, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it13
    "nop ; fmul r0, rf16, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it21
    "nop ; fmul rf8, rf14, r5 ; ldunif",      // it22
    "nop ; fmul r0, rf15, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it23
    "nop ; fmul r0, rf16, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it31
    "nop ; fmul rf9, rf14, r5 ; ldunif",      // it32
    "nop ; fmul r0, rf15, r5",
    "fadd rf9, rf9, r0 ; nop ; ldunif",      // it33
    "nop ; fmul r0, rf16, r5",
    "fadd rf9, rf9, r0 ; nop",
    /* Renormalise in eye space: |N_eye| is not the object-space |n|. */
    "nop ; fmul r0, rf7, rf7",
    "nop ; fmul r1, rf8, rf8",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf9",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop",
    "nop ; fmul rf7, rf7, r4",
    "nop ; fmul rf8, rf8, r4",
    "nop ; fmul rf9, rf9, r4",

    /* ---------------------------------------------------------------- LIGHTING
     * Eye space, one light, ambient + diffuse + specular.
     *
     * r4 IS FREE HERE. It carried 1/w from "or recip, rf7, rf7" up to the
     * "stvpmv 3, r4" above, and nothing reads that value again, so the SFU
     * lookups from there on -- the rsqrt that renormalised N above, and the
     * rsqrt and log/exp lookups below -- can use it without disturbing the
     * matrix core. The block
     * sits between the position stores and the colour stores for exactly that
     * reason.
     *
     * THE UNIFORM TAIL IS POSITIONAL -- ldunif carries no address. It is read
     * in this order and the CPU writes it in this order (draw.c's lit tail,
     * words 21..34): light position (3), shininess (1), diffuse product (3),
     * specular product (3), base colour (3), alpha (1) -- FOURTEEN words, and
     * fourteen instructions minimum: one signal field per instruction is a
     * hardware floor.
     *
     * Words 0..20 of the tail (modelview 12, normal matrix 9) are read in the
     * eye-space block above, right after z_scale/z_offset; nothing else may
     * read the stream in between, or every later word arrives one place off.
     *
     * Every operand pair keeps to at most TWO register-file reads, which is the
     * port limit; partial products live in the accumulators r0-r2.
     */

    /* Zero, made by subtracting rf3 from itself -- the idiom the screen-space
     * conversion above already uses. rf3 holds w_m (1.0, or the real w in the real-w
     * shapes), finite, so rf3 - rf3 is an exact zero and needs no constant. */
    "fsub rf22, rf3, rf3 ; nop",

    /* L = light_position_eye - vertex_position_eye. The light position is in
     * eye space already: GL transforms it by the modelview in force at
     * glLightfv(GL_POSITION) time, and light.c stores it so. */
    "nop ; nop ; ldunif",
    "fsub rf23, r5, rf4 ; nop ; ldunif",
    "fsub rf24, r5, rf5 ; nop ; ldunif",
    "fsub rf25, r5, rf6 ; fmul r0, rf23, rf23",

    /* |L|^2, then r4 = 1/|L|. THE NORMALIZE IS REQUIRED, not an option: the
     * light is positional (w != 0), so GL defines the direction per vertex as
     * normalize(P_light - P_vertex). A constant direction would flatten the
     * specular highlight to one value across a whole surface. */
    "nop ; fmul r1, rf24, rf24",
    "fadd r0, r0, r1 ; fmul r2, rf25, rf25",
    "fadd r0, r0, r2 ; nop",
    /* Magic-waddr SFU, never the ALU-op rsqrt spelling: the validator's
     * sfu_writes counter only inspects magic writes, so the ALU-op form's r4
     * latency is unchecked and a violation would assemble clean and fail on
     * hardware. This form ships in four fragment shaders. */
    "or rsqrt, r0, r0 ; nop",
    /* Exactly ONE instruction between the SFU write and the r4 read. V is
     * eye-space (0,0,1), a constant, so H = L + z needs no uniform and the
     * gap is a nop. */
    "nop ; nop",
    "nop ; fmul rf23, rf23, r4",
    "nop ; fmul rf24, rf24, r4",
    "nop ; fmul rf25, rf25, r4",

    /* H = Lhat + V, the half vector. V is the eye-space view direction
     * (0,0,1), constant: GL_LIGHT_MODEL_LOCAL_VIEWER is not implemented, so
     * the viewer is at infinity. */
    "or rf26, rf23, rf23 ; nop",
    "or rf27, rf24, rf24 ; nop",
    "fadd rf28, rf25, 0x3f800000 ; nop",

    "nop ; fmul r0, rf26, rf26",
    "nop ; fmul r1, rf27, rf27",
    "fadd r0, r0, r1 ; fmul r2, rf28, rf28",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop ; ldunif",                  // latency slot; r5 = shininess
    "nop ; fmul rf26, rf26, r4",
    "nop ; fmul rf27, rf27, r4",
    "nop ; fmul rf28, rf28, r4",

    /* N . Lhat, clamped at zero. N is the eye-space normal, renormalised
     * after the inverse-transpose multiply above -- always, so GL_NORMALIZE
     * is in effect whatever glEnable says (context.h, Normalize_State). */
    "nop ; fmul r0, rf7, rf23",
    "nop ; fmul r1, rf8, rf24",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf25",
    "fadd r0, r0, r2 ; nop",
    "fmax rf29, r0, rf22 ; nop",

    /* N . Hhat, clamped at zero. fmax and not a predicated write: the only
     * conditional register writes in this whole tree are a fragment-stage
     * setmsf, and there are zero examples of predication to copy. */
    "nop ; fmul r0, rf7, rf26",
    "nop ; fmul r1, rf8, rf27",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf28",
    "fadd r0, r0, r2 ; nop",
    /* Clamped to 2^-8 and NOT to zero, which the log below requires: log2(0) is
     * -inf, and shininess 0 would then give 0 * -inf = NaN where GL wants 1. At
     * 2^-8 the smallest representable result is 2^-8 raised to the shininess,
     * which is zero in eight bits for any exponent above 3, so nothing visible
     * changes and the NaN cannot arise. */
    "fmax rf30, r0, 0x3b800000 ; nop",

    /* (N.Hhat) ^ shininess = exp2(shininess * log2(N.Hhat)), for ANY shininess in
     * GL's [0,128] rather than the fixed exponent repeated squaring would give.
     * Both SFU forms are the magic-waddr spelling, as the fog shaders' `exp` is.
     *
     * The result STAYS IN r4 and is used from there by the specular multiplies
     * below -- no SFU lookup follows, so nothing disturbs it, and skipping the
     * move back to a register is what pays for the log and exp. */
    "or log, rf30, rf30 ; nop",
    "nop ; fmul r1, rf29, 0x43000000",   /* specular gate: N.L x 2^7 (log latency slot) */
    "nop ; fmul r0, r4, r5",
    "nop ; fmul r1, r1, 0x43000000",
    "nop ; fmul r1, r1, 0x43000000",
    "fmin r1, r1, 0x3f800000 ; nop",    /* step = min(N.L x 2^21, 1): 1 where N.L >= 2^-21, 0 where N.L <= 0 */
    "fsub r1, r1, 0x3f800000 ; nop",
    "nop ; fmul r1, r1, 0x43000000",    /* (step - 1) x 128 */
    "fadd r0, r0, r1 ; nop",            /* no highlight where N.L <= 0 (GL 1.1 2.13.1) */
    "or exp, r0, r0 ; nop",
    "nop ; nop",

    /* colour = base + diffuse_product * (N.L) + specular_product * (N.H)^shininess.
     * The products are folded on the CPU (light.c), so no light x material
     * multiply happens per vertex. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf31, r5, rf29 ; ldunif",
    "nop ; fmul rf3, r5, rf29 ; ldunif",
    "nop ; fmul rf4, r5, rf29 ; ldunif",
    "nop ; fmul r0, r5, r4 ; ldunif",
    "fadd rf31, rf31, r0 ; fmul r1, r5, r4 ; ldunif",
    "fadd rf3, rf3, r1 ; fmul r2, r5, r4 ; ldunif",
    "fadd rf4, rf4, r2 ; nop",
    "fadd rf31, rf31, r5 ; nop ; ldunif",
    "fadd rf3, rf3, r5 ; nop ; ldunif",
    "fadd rf4, rf4, r5 ; nop ; ldunif",
    "or rf17, r5, r5 ; nop",

    /* GL clamps the final vertex colour to [0,1]. Only the upper clamp is
     * needed: every term above is non-negative, the two dot products having
     * been clamped at zero already.
     *
     * 1.0 IS REMATERIALISED HERE, and not taken from rf3 the way the untextured
     * twin does it. This variant reuses rf3 as its GREEN accumulator above --
     * legal, w_m being dead by then -- so clamping against rf3 would clamp
     * every channel against green. rf30 is dead after the log above. */
    "or rf30, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf14, rf31, rf30 ; nop",
    "fmin rf15, rf3,  rf30 ; nop",
    "fmin rf16, rf4,  rf30 ; nop",

    "stvpmv 4, rf11 ; nop", // s
    "stvpmv 5, rf12 ; nop", // t
    "stvpmv 6, rf14 ; nop", // lit colour r
    "stvpmv 7, rf15 ; nop", // lit colour g
    "stvpmv 8, rf16 ; nop", // lit colour b
    "stvpmv 9, rf17 ; nop", // a = 1.0

    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/*
 * LIT, TEXTURED, REAL PER-VERTEX W, with GL_COLOR_MATERIAL. lit_realw
 * plus the K1 half of light.c's fold: the vertex colour arrives as a fourth
 * attribute at VPM inputs 9..12 and each channel gains
 * C * (K1base + K1diff * N.L + K1spec * spec). With a mode that tracks nothing
 * every K1 is zero and this computes exactly what the host shader does.
 */
static const char* g_vertex_shader_lit_realw_colormaterial_assembly[] = {
    "ldvpmv_in rf3, 3 ; nop",   // the REAL per-vertex w, where lit_textured had 1.0

    "nop ; nop ; ldunifrf.rf10", // scale_p

    /* Separate Y-axis screen-space scale -- rf18, since rf14-17 are
     * already taken by color r/g/b/a in this variant. */
    "nop ; nop ; ldunifrf.rf18", // scale_p_y

    "ldvpmv_in rf0,  0 ; nop", // x_m
    "ldvpmv_in rf1,  1 ; nop", // y_m
    "ldvpmv_in rf2,  2 ; nop", // z_m

    "ldvpmv_in rf11,  4 ; nop", // s
    "ldvpmv_in rf12,  5 ; nop", // t

    /* THE NORMAL, object space, in the registers that hold colour r/g/b,
     * for the same reason as in the untextured variant above: the
     * matrix-multiply section never touches them.
     *
     * VPM input words are 0-2 position + 3-4 s,t + 5-7 normal = EIGHT, one
     * word fewer than the smooth textured shader, the colour record being
     * dropped for a lit draw. Eight is exactly one sector; the field stays
     * at the 2 the combined path already sets, which is harmless. */
    "ldvpmv_in rf14,  6 ; nop", // normal x
    "ldvpmv_in rf15,  7 ; nop", // normal y
    "ldvpmv_in rf16,  8 ; nop", // normal z

    /* Alpha, constant 1.0. */
    "or rf17, 0x3f800000, 0x3f800000 ; nop", // a = 1.0
    /* Matrix multiply -- byte-for-byte identical to g_vertex_shader_assembly. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf4, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",
    "nop ; fmul rf5, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",
    "nop ; fmul rf6, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",
    "nop ; fmul rf7, rf0, r5 ; ldunif",
    "nop ; fmul r0, rf1, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf2, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",
    "nop ; fmul r0, rf3, r5",
    "fadd rf7, rf7, r0 ; nop",

    "or recip, rf7, rf7 ; nop",
    "nop ; nop",
    "nop ; fmul r0, rf4, r4",
    "nop ; fmul r0, r0, rf10",
    "nop ; fmul rf8, r0, 0x43000000",
    "fsub r0, r0, r0 ; nop",
    "fsub r0, r0, rf5 ; nop",
    "nop ; fmul r0, r0, r4",
    "nop ; fmul r0, r0, rf18", // scale_p_y, not the shared scale_p
    "nop ; fmul rf9, r0, 0x43000000",
    "ftoin rf8, rf8 ; nop",
    "ftoin rf9, rf9 ; fmul rf13, rf6, r4",
    /* The Z scale and offset come from the uniform stream
     * (v3d_my_uniforms.z_scale / .z_offset, draw.c), APPENDED after the 16
     * matrix values; the lighting tail (draw.c: modelview, normal matrix,
     * light) follows them, read from the eye-space block below on -- so these
     * two reads must stay between the matrix and the tail's first word. rf0/rf1 held x_m/y_m and are dead from the end of the matrix
     * multiply above to the end of the shader, so no new register is needed.
     * Two instructions of slack before first use; the matrix multiply above
     * proves one is enough. */
    "nop ; nop ; ldunifrf.rf19",          // viewport z scale  (context->sz)   // not rf0: rf0-rf2 must keep the object position
    "nop ; fmul rf13, rf13, rf19 ; ldunifrf.rf20",          // viewport z offset (context->az)
    "fadd rf13, rf13, rf20 ; nop",

    "stvpmv 0, rf8 ; nop",
    "stvpmv 1, rf9 ; nop",
    "stvpmv 2, rf13 ; nop",
    "stvpmv 3, r4 ; nop",

    /* ---- EYE-SPACE LIGHTING. rf4..rf9 are all dead from here: rf4-rf7
     * held the clip position and rf8/rf9 the screen x/y, both already
     * written to the VPM above. ---- */
    "nop ; nop ; ldunif",                   // mv11
    "nop ; fmul rf4, rf0, r5 ; ldunif",      // mv12
    "nop ; fmul r0, rf1, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv13
    "nop ; fmul r0, rf2, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv14
    "nop ; fmul r0, rf3, r5",
    "fadd rf4, rf4, r0 ; nop ; ldunif",      // mv21
    "nop ; fmul rf5, rf0, r5 ; ldunif",      // mv22
    "nop ; fmul r0, rf1, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv23
    "nop ; fmul r0, rf2, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv24
    "nop ; fmul r0, rf3, r5",
    "fadd rf5, rf5, r0 ; nop ; ldunif",      // mv31
    "nop ; fmul rf6, rf0, r5 ; ldunif",      // mv32
    "nop ; fmul r0, rf1, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv33
    "nop ; fmul r0, rf2, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // mv34
    "nop ; fmul r0, rf3, r5",
    "fadd rf6, rf6, r0 ; nop ; ldunif",      // it11
    "nop ; fmul rf7, rf14, r5 ; ldunif",      // it12
    "nop ; fmul r0, rf15, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it13
    "nop ; fmul r0, rf16, r5",
    "fadd rf7, rf7, r0 ; nop ; ldunif",      // it21
    "nop ; fmul rf8, rf14, r5 ; ldunif",      // it22
    "nop ; fmul r0, rf15, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it23
    "nop ; fmul r0, rf16, r5",
    "fadd rf8, rf8, r0 ; nop ; ldunif",      // it31
    "nop ; fmul rf9, rf14, r5 ; ldunif",      // it32
    "nop ; fmul r0, rf15, r5",
    "fadd rf9, rf9, r0 ; nop ; ldunif",      // it33
    "nop ; fmul r0, rf16, r5",
    "fadd rf9, rf9, r0 ; nop",
    /* Renormalise in eye space: |N_eye| is not the object-space |n|. */
    "nop ; fmul r0, rf7, rf7",
    "nop ; fmul r1, rf8, rf8",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf9",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop",
    "nop ; fmul rf7, rf7, r4",
    "nop ; fmul rf8, rf8, r4",
    "nop ; fmul rf9, rf9, r4",

    /* ---------------------------------------------------------------- LIGHTING
     * Eye space, one light, ambient + diffuse + specular.
     *
     * r4 IS FREE HERE. It carried 1/w from "or recip, rf7, rf7" up to the
     * "stvpmv 3, r4" above, and nothing reads that value again, so the SFU
     * lookups from there on -- the rsqrt that renormalised N above, and the
     * rsqrt and log/exp lookups below -- can use it without disturbing the
     * matrix core. The block
     * sits between the position stores and the colour stores for exactly that
     * reason.
     *
     * THE UNIFORM TAIL IS POSITIONAL -- ldunif carries no address. It is read
     * in this order and the CPU writes it in this order (draw.c's lit tail,
     * words 21..34): light position (3), shininess (1), diffuse product (3),
     * specular product (3), base colour (3), alpha (1) -- FOURTEEN words, and
     * fourteen instructions minimum: one signal field per instruction is a
     * hardware floor.
     *
     * Words 0..20 of the tail (modelview 12, normal matrix 9) are read in the
     * eye-space block above, right after z_scale/z_offset; nothing else may
     * read the stream in between, or every later word arrives one place off.
     *
     * Every operand pair keeps to at most TWO register-file reads, which is the
     * port limit; partial products live in the accumulators r0-r2.
     */

    /* Zero, made by subtracting rf3 from itself -- the idiom the screen-space
     * conversion above already uses. rf3 holds w_m (1.0, or the real w in the real-w
     * shapes), finite, so rf3 - rf3 is an exact zero and needs no constant. */
    "fsub rf22, rf3, rf3 ; nop",

    /* L = light_position_eye - vertex_position_eye. The light position is in
     * eye space already: GL transforms it by the modelview in force at
     * glLightfv(GL_POSITION) time, and light.c stores it so. */
    "nop ; nop ; ldunif",
    "fsub rf23, r5, rf4 ; nop ; ldunif",
    "fsub rf24, r5, rf5 ; nop ; ldunif",
    "fsub rf25, r5, rf6 ; fmul r0, rf23, rf23",

    /* |L|^2, then r4 = 1/|L|. THE NORMALIZE IS REQUIRED, not an option: the
     * light is positional (w != 0), so GL defines the direction per vertex as
     * normalize(P_light - P_vertex). A constant direction would flatten the
     * specular highlight to one value across a whole surface. */
    "nop ; fmul r1, rf24, rf24",
    "fadd r0, r0, r1 ; fmul r2, rf25, rf25",
    "fadd r0, r0, r2 ; nop",
    /* Magic-waddr SFU, never the ALU-op rsqrt spelling: the validator's
     * sfu_writes counter only inspects magic writes, so the ALU-op form's r4
     * latency is unchecked and a violation would assemble clean and fail on
     * hardware. This form ships in four fragment shaders. */
    "or rsqrt, r0, r0 ; nop",
    /* Exactly ONE instruction between the SFU write and the r4 read. V is
     * eye-space (0,0,1), a constant, so H = L + z needs no uniform and the
     * gap is a nop. */
    "nop ; nop",
    "nop ; fmul rf23, rf23, r4",
    "nop ; fmul rf24, rf24, r4",
    "nop ; fmul rf25, rf25, r4",

    /* H = Lhat + V, the half vector. V is the eye-space view direction
     * (0,0,1), constant: GL_LIGHT_MODEL_LOCAL_VIEWER is not implemented, so
     * the viewer is at infinity. */
    "or rf26, rf23, rf23 ; nop",
    "or rf27, rf24, rf24 ; nop",
    "fadd rf28, rf25, 0x3f800000 ; nop",

    "nop ; fmul r0, rf26, rf26",
    "nop ; fmul r1, rf27, rf27",
    "fadd r0, r0, r1 ; fmul r2, rf28, rf28",
    "fadd r0, r0, r2 ; nop",
    "or rsqrt, r0, r0 ; nop",
    "nop ; nop ; ldunif",                  // latency slot; r5 = shininess
    "nop ; fmul rf26, rf26, r4",
    "nop ; fmul rf27, rf27, r4",
    "nop ; fmul rf28, rf28, r4",

    /* N . Lhat, clamped at zero. N is the eye-space normal, renormalised
     * after the inverse-transpose multiply above -- always, so GL_NORMALIZE
     * is in effect whatever glEnable says (context.h, Normalize_State). */
    "nop ; fmul r0, rf7, rf23",
    "nop ; fmul r1, rf8, rf24",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf25",
    "fadd r0, r0, r2 ; nop",
    "fmax rf29, r0, rf22 ; nop",

    /* N . Hhat, clamped at zero. fmax and not a predicated write: the only
     * conditional register writes in this whole tree are a fragment-stage
     * setmsf, and there are zero examples of predication to copy. */
    "nop ; fmul r0, rf7, rf26",
    "nop ; fmul r1, rf8, rf27",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf28",
    "fadd r0, r0, r2 ; nop",
    /* Clamped to 2^-8 and NOT to zero, which the log below requires: log2(0) is
     * -inf, and shininess 0 would then give 0 * -inf = NaN where GL wants 1. At
     * 2^-8 the smallest representable result is 2^-8 raised to the shininess,
     * which is zero in eight bits for any exponent above 3, so nothing visible
     * changes and the NaN cannot arise. */
    "fmax rf30, r0, 0x3b800000 ; nop",

    /* (N.Hhat) ^ shininess = exp2(shininess * log2(N.Hhat)), for ANY shininess in
     * GL's [0,128] rather than the fixed exponent repeated squaring would give.
     * Both SFU forms are the magic-waddr spelling, as the fog shaders' `exp` is.
     *
     * The result STAYS IN r4 and is used from there by the specular multiplies
     * below -- no SFU lookup follows, so nothing disturbs it, and skipping the
     * move back to a register is what pays for the log and exp. */
    "or log, rf30, rf30 ; nop",
    "nop ; fmul r1, rf29, 0x43000000",   /* specular gate: N.L x 2^7 (log latency slot) */
    "nop ; fmul r0, r4, r5",
    "nop ; fmul r1, r1, 0x43000000",
    "nop ; fmul r1, r1, 0x43000000",
    "fmin r1, r1, 0x3f800000 ; nop",    /* step = min(N.L x 2^21, 1): 1 where N.L >= 2^-21, 0 where N.L <= 0 */
    "fsub r1, r1, 0x3f800000 ; nop",
    "nop ; fmul r1, r1, 0x43000000",    /* (step - 1) x 128 */
    "fadd r0, r0, r1 ; nop",            /* no highlight where N.L <= 0 (GL 1.1 2.13.1) */
    "or exp, r0, r0 ; nop",
    "nop ; nop",

    /* colour = base + diffuse_product * (N.L) + specular_product * (N.H)^shininess.
     * The products are folded on the CPU (light.c), so no light x material
     * multiply happens per vertex. */
    "nop ; nop ; ldunif",
    "nop ; fmul rf31, r5, rf29 ; ldunif",
    "nop ; fmul rf3, r5, rf29 ; ldunif",
    "nop ; fmul rf4, r5, rf29 ; ldunif",
    "nop ; fmul r0, r5, r4 ; ldunif",
    "fadd rf31, rf31, r0 ; fmul r1, r5, r4 ; ldunif",
    "fadd rf3, rf3, r1 ; fmul r2, r5, r4 ; ldunif",
    "fadd rf4, rf4, r2 ; nop",
    "fadd rf31, rf31, r5 ; nop ; ldunif",
    "fadd rf3, rf3, r5 ; nop ; ldunif",
    "fadd rf4, rf4, r5 ; nop ; ldunif",
    "or rf17, r5, r5 ; nop",
    /* ---- GL_COLOR_MATERIAL: the K1 half of the folded terms ---- */
    "ldvpmv_in rf5, 9 ; nop",
    "ldvpmv_in rf6, 10 ; nop",
    "ldvpmv_in rf7, 11 ; nop",
    "ldvpmv_in rf8, 12 ; nop",
    /* k per channel: base + diffuse*N.L + specular*spec. The tail is
     * grouped by channel, so each group is three consecutive words. */
    "nop ; nop ; ldunif",
    "or rf0, r5, r5 ; nop ; ldunif",
    "nop ; fmul r0, r5, rf29 ; ldunif",
    "nop ; fmul r1, r5, r4 ; ldunif",
    "fadd r0, r0, r1 ; nop",
    "fadd rf0, rf0, r0 ; nop",
    "or rf1, r5, r5 ; nop ; ldunif",
    "nop ; fmul r0, r5, rf29 ; ldunif",
    "nop ; fmul r1, r5, r4 ; ldunif",
    "fadd r0, r0, r1 ; nop",
    "fadd rf1, rf1, r0 ; nop",
    "or rf2, r5, r5 ; nop ; ldunif",
    "nop ; fmul r0, r5, rf29 ; ldunif",
    "nop ; fmul r1, r5, r4 ; ldunif",
    "fadd r0, r0, r1 ; nop",
    "fadd rf2, rf2, r0 ; nop",
    /* accumulate C * k, and the alpha scale still sitting in r5 */
    "nop ; fmul r0, rf0, rf5",
    "nop ; fmul r1, rf1, rf6",
    "nop ; fmul r2, rf2, rf7",
    "fadd rf31, rf31, r0 ; nop",
    "fadd rf3, rf3, r1 ; fmul r0, r5, rf8",
    "fadd rf4, rf4, r2 ; nop",
    "fadd rf17, rf17, r0 ; nop",

    /* GL clamps the final vertex colour to [0,1]. Only the upper clamp is
     * needed: every term above is non-negative, the two dot products having
     * been clamped at zero already.
     *
     * 1.0 IS REMATERIALISED HERE, and not taken from rf3 the way the untextured
     * twin does it. This variant reuses rf3 as its GREEN accumulator above --
     * legal, w_m being dead by then -- so clamping against rf3 would clamp
     * every channel against green. rf30 is dead after the log above. */
    "or rf30, 0x3f800000, 0x3f800000 ; nop",
    "fmin rf14, rf31, rf30 ; nop",
    "fmin rf15, rf3,  rf30 ; nop",
    "fmin rf16, rf4,  rf30 ; nop",

    "stvpmv 4, rf11 ; nop", // s
    "stvpmv 5, rf12 ; nop", // t
    "stvpmv 6, rf14 ; nop", // lit colour r
    "stvpmv 7, rf15 ; nop", // lit colour g
    "stvpmv 8, rf16 ; nop", // lit colour b
    "stvpmv 9, rf17 ; nop", // a = 1.0

    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};


/* ==================================================================
 * SMOOTH POINTS: GL_POINT_SMOOTH
 *
 * These four shaders draw a point as a disc: GL 1.1 antialiasing in RGBA
 * mode multiplies the fragment's alpha by its coverage, and a pixel the
 * point does not cover produces no fragment. Coverage follows MESA's
 * nir_lower_point_smooth (clamp(radius - distance, 0, 1), distance in
 * pixels, discard at 0), with the rasterized point size arriving as a
 * uniform instead of being derived from dFdx.
 *
 * One shader per base shape a point can take: untextured or textured, flat
 * or smooth colour. A point that also needs fog or alpha test keeps the
 * square shader (draw.c selects these only without both).
 *
 * THE POINT COORDINATE. V3D supplies gl_PointCoord as two IMPLICIT
 * varyings, read before every other varying, for a points primitive whose
 * shader record clears disable_implicit_point_line_varyings. MESA reads them
 * first (nir_to_vir.c: point_x/point_y are emitted before
 * ntq_setup_fs_inputs) and does not count them in
 * number_of_varyings_in_fragment_shader. draw.c clears the flag for these
 * four shaders only -- on any other shader the extra two varyings would
 * shift every read.
 *
 * Each shader is its base shader with three insertions:
 *   1. the two implicit reads and the centre distance, at the very start
 *      (registers rf11/rf12, which none of the four bases touch; the
 *      distance ends in rf11, which a thread switch preserves);
 *   2. the coverage block after the base's last uniform read, reading the
 *      point size draw.c appends to the uniform stream, discarding at zero
 *      coverage and scaling alpha;
 *   3. the alphatest variants' passthrough Z write before the colour
 *      packs, so a discarded corner leaves depth alone. It consumes the
 *      0xffffff84 TLB config word draw.c appends after the point size, and
 *      draw.c sets fragment_shader_does_z_writes for these shaders.
 * ================================================================== */

/* Untextured, flat colour (base: g_fragment_shader_untextured_assembly).
 * Uniform words: 4 colour, point size, TLB config. */
static const char* g_fragment_shader_untextured_point_smooth_assembly[] = {
    "nop ; nop ; ldvary.r0",                 // point s/w (implicit, first varying)
    "nop ; fmul r1, r0, rf0",
    "fadd rf11, r1, r5 ; nop",               // rf11 = s
    "nop ; nop ; ldvary.r0",                 // point t/w (implicit)
    "nop ; fmul r1, r0, rf0",
    "fadd rf12, r1, r5 ; nop",               // rf12 = t
    "fsub rf11, rf11, 0x3f000000 ; nop",     // s - 0.5
    "fsub rf12, rf12, 0x3f000000 ; nop",     // t - 0.5
    "nop ; fmul rf11, rf11, rf11",
    "nop ; fmul rf12, rf12, rf12",
    "fadd rf11, rf11, rf12 ; nop",           // d^2, point-coordinate units
    "or rf12, 0x3b800000, 0x3b800000 ; nop", // 2^-8
    "nop ; fmul rf12, rf12, 0x3b800000",     // 2^-16: keeps rsqrt finite at the exact centre
    "fadd rf11, rf11, rf12 ; nop",
    "or rsqrt, rf11, rf11 ; nop",            // SFU: r4 = 1/sqrt(d^2)
    "nop ; nop",                             // SFU latency
    "nop ; fmul rf11, rf11, r4 ; ldunifrf.rf7",             // rf11 = d

    "nop ; nop ; ldunifrf.rf8",  // rf8  = green (uniform 1)
    "nop ; nop ; ldunifrf.rf9",  // rf9  = blue  (uniform 2)
    "nop ; nop ; ldunifrf.rf10", // rf10 = alpha (uniform 3)

    "nop ; nop ; ldunifrf.rf12",             // rf12 = rasterized point size (uniform 4)
    "or rf13, 0x3f000000, 0x3f000000 ; nop", // 0.5
    "fsub rf13, rf13, rf11 ; nop",           // 0.5 - d
    "nop ; fmul rf13, rf13, rf12",           // pixels from this fragment to the rim
    "sub rf12, rf12, rf12 ; nop",            // 0.0
    "fmax rf13, rf13, rf12 ; nop",
    "fmin rf13, rf13, 0x3f800000 ; nop",           // rf13 = coverage
    "fcmp.pushc -, rf13, rf12 ; nop",        // IFA true means 0 >= coverage
    "setmsf.ifa -, 0 ; nop",                 // not covered: no fragment
    "nop ; fmul rf10, rf10, rf13",           // alpha *= coverage

    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- the >=3-instruction gap before the next thrsw
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config word from the uniform stream (uniform 5)
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* Untextured, smooth colour (base: g_fragment_shader_untextured_smooth_assembly).
 * Uniform words: 4 unused colour (draw.c writes them for every untextured
 * draw -- see g_fragment_shader_untextured_smooth_fog_assembly), point size,
 * TLB config. */
static const char* g_fragment_shader_untextured_smooth_point_smooth_assembly[] = {
    "nop ; nop ; ldvary.r0",                 // point s/w (implicit, first varying)
    "nop ; fmul r1, r0, rf0",
    "fadd rf11, r1, r5 ; nop",               // rf11 = s
    "nop ; nop ; ldvary.r0",                 // point t/w (implicit)
    "nop ; fmul r1, r0, rf0",
    "fadd rf12, r1, r5 ; nop",               // rf12 = t
    "fsub rf11, rf11, 0x3f000000 ; nop",     // s - 0.5
    "fsub rf12, rf12, 0x3f000000 ; nop",     // t - 0.5
    "nop ; fmul rf11, rf11, rf11",
    "nop ; fmul rf12, rf12, rf12",
    "fadd rf11, rf11, rf12 ; nop",           // d^2, point-coordinate units
    "or rf12, 0x3b800000, 0x3b800000 ; nop", // 2^-8
    "nop ; fmul rf12, rf12, 0x3b800000",     // 2^-16: keeps rsqrt finite at the exact centre
    "fadd rf11, rf11, rf12 ; nop",
    "or rsqrt, rf11, rf11 ; nop",            // SFU: r4 = 1/sqrt(d^2)
    "nop ; nop",                             // SFU latency
    "nop ; fmul rf11, rf11, r4",             // rf11 = d

    "nop ; nop ; ldvary.r0",   // load r/w
    "nop ; fmul r1, r0, rf0",  // r1 = (r/w) * w
    "fadd rf7, r1, r5 ; nop",  // rf7 = true red
    "nop ; nop ; ldvary.r0",   // load g/w
    "nop ; fmul r1, r0, rf0",  // r1 = (g/w) * w
    "fadd rf8, r1, r5 ; nop",  // rf8 = true green
    "nop ; nop ; ldvary.r0",   // load b/w
    "nop ; fmul r1, r0, rf0",  // r1 = (b/w) * w
    "fadd rf9, r1, r5 ; nop",  // rf9 = true blue
    "nop ; nop ; ldvary.r0",   // load a/w
    "nop ; fmul r1, r0, rf0",  // r1 = (a/w) * w
    "fadd rf10, r1, r5 ; nop ; ldunifrf.rf24", // rf10 = true alpha

    "nop ; nop ; ldunifrf.rf24", // consume col[1], unused
    "nop ; nop ; ldunifrf.rf24", // consume col[2], unused
    "nop ; nop ; ldunifrf.rf24", // consume col[3], unused

    "nop ; nop ; ldunifrf.rf12",             // rf12 = rasterized point size (uniform 4)
    "or rf13, 0x3f000000, 0x3f000000 ; nop", // 0.5
    "fsub rf13, rf13, rf11 ; nop",           // 0.5 - d
    "nop ; fmul rf13, rf13, rf12",           // pixels from this fragment to the rim
    "sub rf12, rf12, rf12 ; nop",            // 0.0
    "fmax rf13, rf13, rf12 ; nop",
    "fmin rf13, rf13, 0x3f800000 ; nop",           // rf13 = coverage
    "fcmp.pushc -, rf13, rf12 ; nop",        // IFA true means 0 >= coverage
    "setmsf.ifa -, 0 ; nop",                 // not covered: no fragment
    "nop ; fmul rf10, rf10, rf13",           // alpha *= coverage

    "nop ; nop ; thrsw", // last-thrsw signal, part 1 of 2
    "nop ; nop ; thrsw", // last-thrsw signal, part 2 of 2
    "nop ; nop",         // filler -- the >=3-instruction gap before the next thrsw
    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config word from the uniform stream (uniform 5)
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* Textured, flat colour (base: g_fragment_shader_textured_colormod_assembly).
 * Uniform words: 2 TMU config (wrtmuc), 4 colour, point size, TLB config.
 * The TMU fetch's own consecutive thrsw pair serves as the last-thread
 * signal, as in the base. */
static const char* g_fragment_shader_textured_point_smooth_assembly[] = {
    "nop ; nop ; ldvary.r0",                 // point s/w (implicit, first varying)
    "nop ; fmul r1, r0, rf0",
    "fadd rf11, r1, r5 ; nop",               // rf11 = s
    "nop ; nop ; ldvary.r0",                 // point t/w (implicit)
    "nop ; fmul r1, r0, rf0",
    "fadd rf12, r1, r5 ; nop",               // rf12 = t
    "fsub rf11, rf11, 0x3f000000 ; nop",     // s - 0.5
    "fsub rf12, rf12, 0x3f000000 ; nop",     // t - 0.5
    "nop ; fmul rf11, rf11, rf11",
    "nop ; fmul rf12, rf12, rf12",
    "fadd rf11, rf11, rf12 ; nop",           // d^2, point-coordinate units
    "or rf12, 0x3b800000, 0x3b800000 ; nop", // 2^-8
    "nop ; fmul rf12, rf12, 0x3b800000",     // 2^-16: keeps rsqrt finite at the exact centre
    "fadd rf11, rf11, rf12 ; nop",
    "or rsqrt, rf11, rf11 ; nop",            // SFU: r4 = 1/sqrt(d^2)
    "nop ; nop",                             // SFU latency
    "nop ; fmul rf11, rf11, r4",             // rf11 = d

    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",
    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",

    "nop ; nop ; ldtmu.rf4",
    "nop ; nop ; ldtmu.rf3",


    "nop ; nop ; ldunifrf.rf5", // rf5 = colour RED multiplier (uniform 2)
    "nop ; fmul rf7, rf4.l, rf5 ; ldunifrf.rf5", // rf7 = texel.r * colour.r
    "nop ; fmul rf8, rf4.h, rf5 ; ldunifrf.rf5", // rf8 = texel.g * colour.g
    "nop ; fmul rf9, rf3.l, rf5 ; ldunifrf.rf24", // rf9 = texel.b * colour.b
    "nop ; fmul rf10, rf3.h, rf24 ; ldunifrf.rf12", // rf10 = tex_alpha * color_alpha

    "or rf13, 0x3f000000, 0x3f000000 ; nop", // 0.5
    "fsub rf13, rf13, rf11 ; nop",           // 0.5 - d
    "nop ; fmul rf13, rf13, rf12",           // pixels from this fragment to the rim
    "sub rf12, rf12, rf12 ; nop",            // 0.0
    "fmax rf13, rf13, rf12 ; nop",
    "fmin rf13, rf13, 0x3f800000 ; nop",           // rf13 = coverage
    "fcmp.pushc -, rf13, rf12 ; nop",        // IFA true means 0 >= coverage
    "setmsf.ifa -, 0 ; nop",                 // not covered: no fragment
    "nop ; fmul rf10, rf10, rf13",           // alpha *= coverage

    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config word from the uniform stream (uniform 7)
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/* Textured, smooth colour (base: g_fragment_shader_textured_smooth_assembly,
 * the `combined` GL_MODULATE shader). Uniform words: 2 TMU config (wrtmuc),
 * point size, TLB config. */
static const char* g_fragment_shader_textured_smooth_point_smooth_assembly[] = {
    "nop ; nop ; ldvary.r0",                 // point s/w (implicit, first varying)
    "nop ; fmul r1, r0, rf0",
    "fadd rf11, r1, r5 ; nop",               // rf11 = s
    "nop ; nop ; ldvary.r0",                 // point t/w (implicit)
    "nop ; fmul r1, r0, rf0",
    "fadd rf12, r1, r5 ; nop",               // rf12 = t
    "fsub rf11, rf11, 0x3f000000 ; nop",     // s - 0.5
    "fsub rf12, rf12, 0x3f000000 ; nop",     // t - 0.5
    "nop ; fmul rf11, rf11, rf11",
    "nop ; fmul rf12, rf12, rf12",
    "fadd rf11, rf11, rf12 ; nop",           // d^2, point-coordinate units
    "or rf12, 0x3b800000, 0x3b800000 ; nop", // 2^-8
    "nop ; fmul rf12, rf12, 0x3b800000",     // 2^-16: keeps rsqrt finite at the exact centre
    "fadd rf11, rf11, rf12 ; nop",
    "or rsqrt, rf11, rf11 ; nop",            // SFU: r4 = 1/sqrt(d^2)
    "nop ; nop",                             // SFU latency
    "nop ; fmul rf11, rf11, r4",             // rf11 = d

    "nop ; nop ; ldvary.r0 ; wrtmuc",
    "nop ; fmul r1, r0, rf0 ; wrtmuc",
    "fadd rf6, r1, r5 ; nop ; ldvary.r0",
    "nop ; fmul r1, r0, rf0",
    "fadd rf5, r1, r5 ; nop",

    "nop ; nop",
    "or tmut, rf5, rf5 ; nop ; thrsw",
    "nop ; nop ; thrsw",
    "or tmus, rf6, rf6 ; nop",
    "nop ; nop ; ldtmu.rf4", // texel channel pair 0,1 (.l,.h)
    "nop ; nop ; ldtmu.rf3", // texel channel pair 2,3 (.l,.h)

    "nop ; nop ; ldvary.r0",    // load r/w
    "nop ; fmul r1, r0, rf0",   // r1 = r/w * w
    "fadd rf20, r1, r5 ; nop",  // rf20 = true vertex red
    "nop ; nop ; ldvary.r0",    // load g/w
    "nop ; fmul r1, r0, rf0",   // r1 = g/w * w
    "fadd rf21, r1, r5 ; nop",  // rf21 = true vertex green
    "nop ; nop ; ldvary.r0",    // load b/w
    "nop ; fmul r1, r0, rf0",   // r1 = b/w * w
    "fadd rf22, r1, r5 ; fmul rf8, rf4.h, rf21",  // rf22 = true vertex blue
    "nop ; nop ; ldvary.r0",    // load a/w
    "nop ; fmul r1, r0, rf0",   // r1 = a/w * w
    "fadd rf23, r1, r5 ; fmul rf7, rf4.l, rf20",  // rf23 = true vertex alpha

    "nop ; fmul rf9, rf3.l, rf22",  // ch2 = texel ch2 * vertex blue  (TLB slot 2)
    "nop ; fmul rf10, rf3.h, rf23 ; ldunifrf.rf12", // ch3 = texel ch3 * vertex alpha (TLB slot 3)

    "or rf13, 0x3f000000, 0x3f000000 ; nop", // 0.5
    "fsub rf13, rf13, rf11 ; nop",           // 0.5 - d
    "nop ; fmul rf13, rf13, rf12",           // pixels from this fragment to the rim
    "sub rf12, rf12, rf12 ; nop",            // 0.0
    "fmax rf13, rf13, rf12 ; nop",
    "fmin rf13, rf13, 0x3f800000 ; nop",           // rf13 = coverage
    "fcmp.pushc -, rf13, rf12 ; nop",        // IFA true means 0 >= coverage
    "setmsf.ifa -, 0 ; nop",                 // not covered: no fragment
    "nop ; fmul rf10, rf10, rf13",           // alpha *= coverage

    "or tlbu, rf10, rf10 ; nop", // passthrough Z write; config word from the uniform stream (uniform 3)
    "vfpack tlb, rf7, rf8  ; nop ; thrsw", // thread-end thrsw
    "vfpack tlb, rf9, rf10 ; nop",
    "nop                   ; nop",
};

/*
 * THE MULTI-LIGHT VERTEX SHADERS, spliced at assembly time (v3d_assemble_multilight):
 *
 *   VERTEX_LIT's (or VERTEX_LIT_TEXTURED's) code up to its lighting block --
 *   position, clip transform, screen x/y/z, P_eye in rf4-6, the renormalised
 *   N_eye in rf7-9 -- then g_lit_n_tail_assembly, then g_lit_n_light_assembly
 *   once per light (2, 4 or 8 times: the uniform stream is positional, so the
 *   same text reads the next light's words), then the epilogue.
 *
 * Registers, both shapes: rf3 = 1.0 (w_m), zero rf18, tiny rf10 (2^-16, the
 * floor for d^2 and |H|^2 -- so neither rsqrt sees 0: a point light at the
 * vertex, or one straight behind it, where H = Lhat + (0,0,1) = 0; a NaN there
 * would pass the specular gate, which adds to the log), shininess rf28, the colour sums rf29-31, alpha rf17. Per
 * light: L / Lhat rf19-21, d^2 rf23, N.L rf22, H rf25-27, temporaries rf0-2,
 * the attenuation in accumulator r3. s,t stay in rf11-12 (textured). The
 * footprint is VERTEX_LIT's whatever the light count: every block reuses the
 * same temporaries, and only the three sums live across blocks.
 *
 * Timing (V3D 4.2): a register-file value is read two or more instructions
 * after it is written; at most two register-file reads an instruction (a small
 * immediate takes one); an SFU result is read from r4 two or more instructions
 * after the SFU, with no other SFU in between; ldunif's r5 is read by the next
 * instruction.
 *
 * Uniforms after the eye-space part's 21 (modelview rows 1-3, normal matrix):
 * shininess, base colour (3), alpha, then per light position (3), k0 k1 k2,
 * ambient product (3), diffuse product (3), specular product (3) -- draw.c's
 * multi-light tail (d_LitTailLight).
 */
static const char* g_lit_n_tail_assembly[] = {
    "fsub rf18, rf3, rf3 ; nop", /* zero (w_m - w_m) */
    "nop ; fmul rf10, 0x3b800000, 0x3b800000", /* tiny = 2^-16: the floor for d^2 */
    "nop ; nop ; ldunif", /* r5 <- shininess */
    "or rf28, r5, r5 ; nop ; ldunif", /* shininess; r5 <- base r */
    "or rf29, r5, r5 ; nop ; ldunif", /* sum r = base r; r5 <- base g */
    "or rf30, r5, r5 ; nop ; ldunif", /* r5 <- base b */
    "or rf31, r5, r5 ; nop ; ldunif", /* r5 <- alpha */
    "or rf17, r5, r5 ; nop", /* alpha */
};

/* One light: L, |L| and the attenuation 1/(k0 + k1 d + k2 d^2), then the
 * one-light shader's diffuse and gated specular, the ambient product
 * attenuated too (GL 1.1 2.13.1), all added to the sums. */
static const char* g_lit_n_light_assembly[] = {
    /* L = Pos_i - P_eye; d2 = L.L (floored); Lhat = L / |L|; d = |L| */
    "nop ; nop ; ldunif", /* r5 <- px */
    "fsub rf19, r5, rf4 ; nop ; ldunif", /* Lx; r5 <- py */
    "fsub rf20, r5, rf5 ; nop ; ldunif", /* Ly; r5 <- pz */
    "fsub rf21, r5, rf6 ; fmul r0, rf19, rf19", /* Lz; Lx^2 */
    "nop ; fmul r1, rf20, rf20",
    "fadd r0, r0, r1 ; fmul r2, rf21, rf21",
    "fadd r0, r0, r2 ; nop",
    "fmax r0, r0, rf10 ; nop", /* d2 >= 2^-16: no rsqrt(0) */
    "or rsqrt, r0, r0 ; nop", /* r4 <- 1/|L| */
    "or rf23, r0, r0 ; nop", /* d2 (SFU latency slot) */
    "nop ; fmul rf19, rf19, r4", /* Lhat */
    "nop ; fmul rf20, rf20, r4",
    "nop ; fmul rf21, rf21, r4 ; ldunif", /* r5 <- k0 */
    "or r2, r5, r5 ; fmul r1, rf23, r4 ; ldunif", /* k0; d = d2/|L|; r5 <- k1 */
    "nop ; fmul r0, r5, r1 ; ldunif", /* k1 d; r5 <- k2 */
    "fadd r2, r2, r0 ; fmul r0, r5, rf23", /* k0 + k1 d; k2 d2 */
    "fadd r2, r2, r0 ; nop", /* denominator */
    "or recip, r2, r2 ; nop", /* r4 <- attenuation */
    "fadd rf27, rf21, rf3 ; nop", /* Hz = Lhat z + 1 (viewer at infinity) */
    "or r3, r4, r4 ; fmul r0, rf19, rf19", /* att in r3; Hx^2 (Hx = Lhat x) */
    "nop ; fmul r1, rf20, rf20",
    "fadd r0, r0, r1 ; fmul r2, rf27, rf27",
    "fadd r0, r0, r2 ; nop",
    "fmax r0, r0, rf10 ; nop", /* |H|^2 >= 2^-16: a light straight behind gives H = 0, not NaN */
    "or rsqrt, r0, r0 ; nop", /* r4 <- 1/|H| */
    "nop ; fmul r0, rf7, rf19", /* N.Lhat, first product (latency slot) */
    "nop ; fmul rf25, rf19, r4", /* Hhat */
    "nop ; fmul rf26, rf20, r4",
    "nop ; fmul rf27, rf27, r4",
    "nop ; fmul r1, rf8, rf20",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf21",
    "fadd r0, r0, r2 ; nop",
    "fmax rf22, r0, rf18 ; nop", /* NL = max(N.Lhat, 0) */
    "nop ; fmul r0, rf7, rf25", /* N.Hhat */
    "nop ; fmul r1, rf8, rf26",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf27",
    "fadd r0, r0, r2 ; nop",
    "fmax log, r0, 0x3b800000 ; nop", /* r4 <- log2(max(N.H, 2^-8)) */
    "nop ; fmul r1, rf22, 0x43000000", /* specular gate: NL x 2^7 */
    "nop ; fmul r0, r4, rf28", /* shininess x log2(N.H) */
    "nop ; fmul r1, r1, 0x43000000",
    "nop ; fmul r1, r1, 0x43000000",
    "fmin r1, r1, 0x3f800000 ; nop", /* step: 1 where NL >= 2^-21, 0 where NL <= 0 */
    "fsub r1, r1, 0x3f800000 ; nop",
    "nop ; fmul r1, r1, 0x43000000", /* (step - 1) x 128 */
    "fadd r0, r0, r1 ; nop",
    "or exp, r0, r0 ; nop", /* r4 <- specular factor */
    "nop ; nop ; ldunif", /* r5 <- ambient r */
    "or rf0, r5, r5 ; nop ; ldunif", /* r5 <- ambient g */
    "or rf1, r5, r5 ; nop ; ldunif", /* r5 <- ambient b */
    "or rf2, r5, r5 ; nop ; ldunif", /* r5 <- diffuse r */
    "nop ; fmul r0, r5, rf22 ; ldunif", /* r5 <- diffuse g */
    "fadd rf0, rf0, r0 ; fmul r1, r5, rf22 ; ldunif", /* r5 <- diffuse b */
    "fadd rf1, rf1, r1 ; fmul r2, r5, rf22 ; ldunif", /* r5 <- specular r */
    "fadd rf2, rf2, r2 ; fmul r0, r5, r4 ; ldunif", /* r5 <- specular g */
    "fadd rf0, rf0, r0 ; fmul r1, r5, r4 ; ldunif", /* r5 <- specular b */
    "fadd rf1, rf1, r1 ; fmul r2, r5, r4",
    "fadd rf2, rf2, r2 ; fmul r0, rf0, r3", /* att x (amb + NL d + spec s) */
    "fadd rf29, rf29, r0 ; fmul r1, rf1, r3",
    "fadd rf30, rf30, r1 ; fmul r2, rf2, r3",
    "fadd rf31, rf31, r2 ; nop",
};

/*
 * THE SPOT TWINS (VERTEX_LIT_SPOT_N2 .. _TEXTURED_SPOT_N8), taken by a draw
 * with at least one spot light (draw.c, d_LitTier): the same splice with
 * g_lit_n_spot_tail_assembly and g_lit_n_spot_light_assembly. A draw without
 * one keeps the shaders above, word for word.
 *
 * GL 1.1 2.13.1's spot factor, per light: with s = -Lhat . Sdir (the cosine
 * between the spot axis and the direction from the light to the vertex),
 * spot = s^exponent inside the cone (s >= cos cutoff), 0 outside it, 1 for
 * cutoff 180. It multiplies the attenuation, so it scales the light's ambient,
 * diffuse and specular alike. Without a branch:
 *
 *   s       = D . L / |L|, D = -Sdir normalised (draw.c sends it so); the dot
 *             product is taken on L before the normalise, in slots the block
 *             leaves free, and divided by |L| with the same rsqrt
 *   power   = exp2(exponent x log2(max(s, 2^-8))) -- the floor keeps the log
 *             finite (s is 0 or negative outside the cone, where the step
 *             below zeroes it anyway); exponent 0 gives exp2(0) = 1; the
 *             exp's input stays >= -1024, as the specular power's does
 *   step    = min(max(s x 2^21 - c, 0), 1), c = cos(cutoff) x 2^21 - 1 from
 *             draw.c: 1 where s >= cos(cutoff), 0 where s <= cos(cutoff) -
 *             2^-21 -- #35's gate, the edge at the cone itself
 *   att    *= step x power
 *
 * A light that is not a spot, and a padding slot, get D = 0, exponent 0 and
 * c = -2^22: step 1, power exp2(0) = 1, its terms as in the plain block.
 *
 * Registers on top of the plain block's: rf24 = 2^21 (the tail), D . L in
 * rf13, s x 2^21 and then the step in rf14 -- free in both shapes once the
 * eye-space part has run (rf13 held the screen z, rf14 part of the object
 * normal, rf24 the untextured shape's viewport z offset; the epilogues only
 * write rf14). Still rf0-rf31, whatever the light count. The extra work goes
 * into the plain block's empty ALU slots, so the spot block is as long as the
 * plain one: 61 instructions. Its SFU lookups fall in the plain block's gaps: log
 * between the attenuation's recip and the half vector's rsqrt, exp between
 * that rsqrt and the specular log, each result read before the next lookup.
 * A light that is not a spot gives the plain block's result bit for bit.
 *
 * Uniforms per light (20, draw.c's d_LitTailLight with spot set): position
 * (3), D (3), k0 k1 k2, exponent, c, ambient product (3), diffuse product (3),
 * specular product (3).
 */
static const char* g_lit_n_spot_tail_assembly[] = {
    "fsub rf18, rf3, rf3 ; fmul rf24, 0x43000000, 0x43000000", /* zero; 2^14 */
    "nop ; fmul rf10, 0x3b800000, 0x3b800000", /* tiny = 2^-16: the floor for d^2 */
    "nop ; nop ; ldunif", /* r5 <- shininess */
    "or rf28, r5, r5 ; nop ; ldunif", /* shininess; r5 <- base r */
    "or rf29, r5, r5 ; nop ; ldunif", /* sum r = base r; r5 <- base g */
    "or rf30, r5, r5 ; nop ; ldunif", /* r5 <- base b */
    "or rf31, r5, r5 ; nop ; ldunif", /* r5 <- alpha */
    "or rf17, r5, r5 ; fmul rf24, rf24, 0x43000000", /* alpha; 2^21, the cone step's scale */
};

/* One light with its spot factor: g_lit_n_light_assembly with the spot work
 * paired into its empty slots (marked "spot"). */
static const char* g_lit_n_spot_light_assembly[] = {
    /* L = Pos_i - P_eye; d2 = L.L (floored); Lhat = L / |L|; d = |L| */
    "nop ; nop ; ldunif", /* r5 <- px */
    "fsub rf19, r5, rf4 ; nop ; ldunif", /* Lx; r5 <- py */
    "fsub rf20, r5, rf5 ; nop ; ldunif", /* Ly; r5 <- pz */
    "fsub rf21, r5, rf6 ; fmul r0, rf19, rf19 ; ldunif", /* Lz; Lx^2; r5 <- Dx */
    "nop ; fmul r1, rf20, rf20",
    "fadd r0, r0, r1 ; fmul r2, rf21, rf21",
    "fadd r0, r0, r2 ; fmul r1, r5, rf19 ; ldunif", /* spot: Dx Lx; r5 <- Dy */
    "fmax r0, r0, rf10 ; fmul r2, r5, rf20 ; ldunif", /* d2 >= 2^-16; spot: Dy Ly; r5 <- Dz */
    "or rsqrt, r0, r0 ; fmul r3, r5, rf21", /* r4 <- 1/|L|; spot: Dz Lz */
    "or rf23, r0, r0 ; nop", /* d2 (SFU latency slot) */
    "fadd r1, r1, r2 ; fmul rf19, rf19, r4", /* spot; Lhat */
    "fadd rf13, r1, r3 ; fmul rf20, rf20, r4", /* spot: D.L */
    "nop ; fmul rf21, rf21, r4 ; ldunif", /* r5 <- k0 */
    "or r2, r5, r5 ; fmul r1, rf23, r4 ; ldunif", /* k0; d = d2/|L|; r5 <- k1 */
    "nop ; fmul r0, r5, r1 ; ldunif", /* k1 d; r5 <- k2 */
    "fadd r2, r2, r0 ; fmul r0, r5, rf23 ; ldunif", /* k0 + k1 d; k2 d2; r5 <- exponent */
    "fadd r2, r2, r0 ; fmul r1, rf13, r4", /* denominator; spot: s = D.L / |L| */
    "or recip, r2, r2 ; fmul rf14, r1, rf24", /* r4 <- attenuation; spot: s x 2^21 */
    "fadd rf27, rf21, rf3 ; nop", /* Hz = Lhat z + 1 (viewer at infinity) */
    "or r3, r4, r4 ; fmul r0, rf19, rf19", /* att in r3; Hx^2 (Hx = Lhat x) */
    "fmax log, r1, 0x3b800000 ; fmul r1, rf20, rf20", /* spot: r4 <- log2(max(s, 2^-8)) */
    "fadd r0, r0, r1 ; fmul r2, rf27, rf27",
    "fadd r0, r0, r2 ; fmul r1, r4, r5 ; ldunif", /* spot: exponent x log2 s; r5 <- c */
    "fmax r0, r0, rf10 ; nop", /* |H|^2 >= 2^-16: a light straight behind gives H = 0, not NaN */
    "or rsqrt, r0, r0 ; nop", /* r4 <- 1/|H| */
    "nop ; fmul r0, rf7, rf19", /* N.Lhat, first product (latency slot) */
    "fsub r2, rf14, r5 ; fmul rf25, rf19, r4", /* spot: s x 2^21 - c; Hhat */
    "fmax r2, r2, rf18 ; fmul rf26, rf20, r4", /* spot: >= 0 */
    "fmin rf14, r2, rf3 ; fmul rf27, rf27, r4", /* spot: step, <= 1 */
    "or exp, r1, r1 ; fmul r1, rf8, rf20", /* spot: r4 <- s^exponent */
    "fadd r0, r0, r1 ; fmul r2, rf9, rf21",
    "fadd r0, r0, r2 ; fmul r3, r3, rf14", /* spot: att x step */
    "fmax rf22, r0, rf18 ; fmul r3, r3, r4", /* NL = max(N.Lhat, 0); spot: att x step x s^exponent */
    "nop ; fmul r0, rf7, rf25", /* N.Hhat */
    "nop ; fmul r1, rf8, rf26",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf27",
    "fadd r0, r0, r2 ; nop",
    "fmax log, r0, 0x3b800000 ; nop", /* r4 <- log2(max(N.H, 2^-8)) */
    "nop ; fmul r1, rf22, 0x43000000", /* specular gate: NL x 2^7 */
    "nop ; fmul r0, r4, rf28", /* shininess x log2(N.H) */
    "nop ; fmul r1, r1, 0x43000000",
    "nop ; fmul r1, r1, 0x43000000",
    "fmin r1, r1, 0x3f800000 ; nop", /* step: 1 where NL >= 2^-21, 0 where NL <= 0 */
    "fsub r1, r1, 0x3f800000 ; nop",
    "nop ; fmul r1, r1, 0x43000000", /* (step - 1) x 128 */
    "fadd r0, r0, r1 ; nop",
    "or exp, r0, r0 ; nop", /* r4 <- specular factor */
    "nop ; nop ; ldunif", /* r5 <- ambient r */
    "or rf0, r5, r5 ; nop ; ldunif", /* r5 <- ambient g */
    "or rf1, r5, r5 ; nop ; ldunif", /* r5 <- ambient b */
    "or rf2, r5, r5 ; nop ; ldunif", /* r5 <- diffuse r */
    "nop ; fmul r0, r5, rf22 ; ldunif", /* r5 <- diffuse g */
    "fadd rf0, rf0, r0 ; fmul r1, r5, rf22 ; ldunif", /* r5 <- diffuse b */
    "fadd rf1, rf1, r1 ; fmul r2, r5, rf22 ; ldunif", /* r5 <- specular r */
    "fadd rf2, rf2, r2 ; fmul r0, r5, r4 ; ldunif", /* r5 <- specular g */
    "fadd rf0, rf0, r0 ; fmul r1, r5, r4 ; ldunif", /* r5 <- specular b */
    "fadd rf1, rf1, r1 ; fmul r2, r5, r4",
    "fadd rf2, rf2, r2 ; fmul r0, rf0, r3", /* att x step x power x (amb + NL d + spec s) */
    "fadd rf29, rf29, r0 ; fmul r1, rf1, r3",
    "fadd rf30, rf30, r1 ; fmul r2, rf2, r3",
    "fadd rf31, rf31, r2 ; nop",
};

/*
 * THE LOCAL-VIEWER TWINS (VERTEX_LIT_LOCAL_N2 .. _TEXTURED_LOCAL_N8), taken by
 * a multi-light draw under GL_LIGHT_MODEL_LOCAL_VIEWER (d_LitTier): the spot
 * splice with the view direction V = -P_eye / |P_eye| in place of (0,0,1). The
 * tail keeps U = P_eye / |P_eye| = -V in rf15, rf16 and rf18 (free in both
 * shapes past the eye-space part), so the zero rf18 held is the small
 * immediate 0 here. The light block forms H = Lhat - U in rf25-27 and
 * normalises it in place: 62 instructions, one more than the spot block's.
 * Uniforms as the spot twins'.
 */
static const char* g_lit_n_local_tail_assembly[] = {
    "nop ; fmul rf10, 0x3b800000, 0x3b800000", /* tiny = 2^-16: the floor for d^2 and |P|^2 */
    "nop ; fmul r0, rf4, rf4", /* |P|^2 */
    "nop ; fmul r1, rf5, rf5",
    "fadd r0, r0, r1 ; fmul r2, rf6, rf6",
    "fadd r0, r0, r2 ; fmul rf24, 0x43000000, 0x43000000", /* 2^14 */
    "fmax rsqrt, r0, rf10 ; nop", /* r4 <- 1/|P|: a vertex at the eye gives U = 0, not NaN */
    "nop ; nop ; ldunif", /* r5 <- shininess */
    "or rf28, r5, r5 ; fmul rf15, rf4, r4 ; ldunif", /* shininess; Ux; r5 <- base r */
    "or rf29, r5, r5 ; fmul rf16, rf5, r4 ; ldunif", /* sum r = base r; Uy; r5 <- base g */
    "or rf30, r5, r5 ; fmul rf18, rf6, r4 ; ldunif", /* Uz; r5 <- base b */
    "or rf31, r5, r5 ; nop ; ldunif", /* r5 <- alpha */
    "or rf17, r5, r5 ; fmul rf24, rf24, 0x43000000", /* alpha; 2^21, the cone step's scale */
};

/* One light: g_lit_n_spot_light_assembly with H = Lhat - U (marked "local"). */
static const char* g_lit_n_local_light_assembly[] = {
    /* L = Pos_i - P_eye; d2 = L.L (floored); Lhat = L / |L|; d = |L| */
    "nop ; nop ; ldunif", /* r5 <- px */
    "fsub rf19, r5, rf4 ; nop ; ldunif", /* Lx; r5 <- py */
    "fsub rf20, r5, rf5 ; nop ; ldunif", /* Ly; r5 <- pz */
    "fsub rf21, r5, rf6 ; fmul r0, rf19, rf19 ; ldunif", /* Lz; Lx^2; r5 <- Dx */
    "nop ; fmul r1, rf20, rf20",
    "fadd r0, r0, r1 ; fmul r2, rf21, rf21",
    "fadd r0, r0, r2 ; fmul r1, r5, rf19 ; ldunif", /* spot: Dx Lx; r5 <- Dy */
    "fmax r0, r0, rf10 ; fmul r2, r5, rf20 ; ldunif", /* d2 >= 2^-16; spot: Dy Ly; r5 <- Dz */
    "or rsqrt, r0, r0 ; fmul r3, r5, rf21", /* r4 <- 1/|L|; spot: Dz Lz */
    "or rf23, r0, r0 ; nop", /* d2 (SFU latency slot) */
    "fadd r1, r1, r2 ; fmul rf19, rf19, r4", /* spot; Lhat */
    "fadd rf13, r1, r3 ; fmul rf20, rf20, r4", /* spot: D.L */
    "nop ; fmul rf21, rf21, r4 ; ldunif", /* r5 <- k0 */
    "fsub rf25, rf19, rf15 ; nop", /* local: Hx = Lhat x - Ux */
    "or r2, r5, r5 ; fmul r1, rf23, r4 ; ldunif", /* k0; d = d2/|L|; r5 <- k1 */
    "fsub rf26, rf20, rf16 ; fmul r0, r5, r1 ; ldunif", /* local: Hy; k1 d; r5 <- k2 */
    "fadd r2, r2, r0 ; fmul r0, r5, rf23 ; ldunif", /* k0 + k1 d; k2 d2; r5 <- exponent */
    "fadd r2, r2, r0 ; fmul r1, rf13, r4", /* denominator; spot: s = D.L / |L| */
    "or recip, r2, r2 ; fmul rf14, r1, rf24", /* r4 <- attenuation; spot: s x 2^21 */
    "fsub rf27, rf21, rf18 ; nop", /* local: Hz */
    "or r3, r4, r4 ; fmul r0, rf25, rf25", /* att in r3; Hx^2 */
    "fmax log, r1, 0x3b800000 ; fmul r1, rf26, rf26", /* spot: r4 <- log2(max(s, 2^-8)) */
    "fadd r0, r0, r1 ; fmul r2, rf27, rf27",
    "fadd r0, r0, r2 ; fmul r1, r4, r5 ; ldunif", /* spot: exponent x log2 s; r5 <- c */
    "fmax r0, r0, rf10 ; nop", /* |H|^2 >= 2^-16: a light straight behind gives H = 0, not NaN */
    "or rsqrt, r0, r0 ; nop", /* r4 <- 1/|H| */
    "nop ; fmul r0, rf7, rf19", /* N.Lhat, first product (latency slot) */
    "fsub r2, rf14, r5 ; fmul rf25, rf25, r4", /* spot: s x 2^21 - c; Hhat */
    "fmax r2, r2, 0 ; fmul rf26, rf26, r4", /* spot: >= 0 */
    "fmin rf14, r2, rf3 ; fmul rf27, rf27, r4", /* spot: step, <= 1 */
    "or exp, r1, r1 ; fmul r1, rf8, rf20", /* spot: r4 <- s^exponent */
    "fadd r0, r0, r1 ; fmul r2, rf9, rf21",
    "fadd r0, r0, r2 ; fmul r3, r3, rf14", /* spot: att x step */
    "fmax rf22, r0, 0 ; fmul r3, r3, r4", /* NL = max(N.Lhat, 0); spot: att x step x s^exponent */
    "nop ; fmul r0, rf7, rf25", /* N.Hhat */
    "nop ; fmul r1, rf8, rf26",
    "fadd r0, r0, r1 ; fmul r2, rf9, rf27",
    "fadd r0, r0, r2 ; nop",
    "fmax log, r0, 0x3b800000 ; nop", /* r4 <- log2(max(N.H, 2^-8)) */
    "nop ; fmul r1, rf22, 0x43000000", /* specular gate: NL x 2^7 */
    "nop ; fmul r0, r4, rf28", /* shininess x log2(N.H) */
    "nop ; fmul r1, r1, 0x43000000",
    "nop ; fmul r1, r1, 0x43000000",
    "fmin r1, r1, 0x3f800000 ; nop", /* step: 1 where NL >= 2^-21, 0 where NL <= 0 */
    "fsub r1, r1, 0x3f800000 ; nop",
    "nop ; fmul r1, r1, 0x43000000", /* (step - 1) x 128 */
    "fadd r0, r0, r1 ; nop",
    "or exp, r0, r0 ; nop", /* r4 <- specular factor */
    "nop ; nop ; ldunif", /* r5 <- ambient r */
    "or rf0, r5, r5 ; nop ; ldunif", /* r5 <- ambient g */
    "or rf1, r5, r5 ; nop ; ldunif", /* r5 <- ambient b */
    "or rf2, r5, r5 ; nop ; ldunif", /* r5 <- diffuse r */
    "nop ; fmul r0, r5, rf22 ; ldunif", /* r5 <- diffuse g */
    "fadd rf0, rf0, r0 ; fmul r1, r5, rf22 ; ldunif", /* r5 <- diffuse b */
    "fadd rf1, rf1, r1 ; fmul r2, r5, rf22 ; ldunif", /* r5 <- specular r */
    "fadd rf2, rf2, r2 ; fmul r0, r5, r4 ; ldunif", /* r5 <- specular g */
    "fadd rf0, rf0, r0 ; fmul r1, r5, r4 ; ldunif", /* r5 <- specular b */
    "fadd rf1, rf1, r1 ; fmul r2, r5, r4",
    "fadd rf2, rf2, r2 ; fmul r0, rf0, r3", /* att x step x power x (amb + NL d + spec s) */
    "fadd rf29, rf29, r0 ; fmul r1, rf1, r3",
    "fadd rf30, rf30, r1 ; fmul r2, rf2, r3",
    "fadd rf31, rf31, r2 ; nop",
};

/* VERTEX_LIT_REALW's multi-light twins: between its eye-space part and the
 * tail, P_eye divided by the real w (GL 1.1 2.13.1 lights from the
 * dehomogenised position; 1/w held to +-2^21, so a vertex at w = 0 lights as a
 * far point, not NaN), and rf3 back to the 1.0 the blocks and epilogue take. */
static const char* g_lit_n_realw_pre_assembly[] = {
    "nop ; fmul rf13, 0x43000000, 0x43000000", /* 2^14 */
    "or recip, rf3, rf3 ; nop", /* r4 <- 1/w */
    "nop ; fmul rf13, rf13, 0x43000000", /* 2^21 */
    "or rf3, 0x3f800000, 0x3f800000 ; nop", /* rf3 = 1.0 from here */
    "fmin r0, r4, rf13 ; nop", /* 1/w <= 2^21 */
    "fsub r1, rf13, rf13 ; nop",
    "fsub r1, r1, rf13 ; nop", /* -2^21 */
    "fmax r0, r0, r1 ; nop", /* 1/w >= -2^21 */
    "nop ; fmul rf4, rf4, r0", /* P / w */
    "nop ; fmul rf5, rf5, r0",
    "nop ; fmul rf6, rf6, r0",
};

/* VERTEX_LIT_MULTITEXTURE's outputs: unit 0's s,t (unit 1's went out before
 * the lighting), the colour clamped to 1.0 in words 8-10, and alpha. */
static const char* g_lit_n_multitexture_epilogue_assembly[] = {
    "fmin rf14, rf29, rf3 ; nop",
    "fmin rf15, rf30, rf3 ; nop",
    "fmin rf16, rf31, rf3 ; nop",
    "stvpmv 4, rf11 ; nop", /* s */
    "stvpmv 5, rf12 ; nop", /* t */
    "stvpmv 8, rf14 ; nop", /* lit colour r */
    "stvpmv 9, rf15 ; nop", /* lit colour g */
    "stvpmv 10, rf16 ; nop", /* lit colour b */
    "stvpmv 11, rf17 ; nop", /* alpha */
    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/* VERTEX_LIT's outputs: the colour clamped to 1.0, and alpha. */
static const char* g_lit_n_epilogue_assembly[] = {
    "fmin rf11, rf29, rf3 ; nop",
    "fmin rf12, rf30, rf3 ; nop",
    "fmin rf14, rf31, rf3 ; nop",
    "stvpmv 4, rf11 ; nop", /* lit colour r */
    "stvpmv 5, rf12 ; nop", /* lit colour g */
    "stvpmv 6, rf14 ; nop", /* lit colour b */
    "stvpmv 7, rf17 ; nop", /* alpha */
    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};

/* VERTEX_LIT_TEXTURED's outputs: s,t, the colour clamped to 1.0, and alpha. */
static const char* g_lit_n_textured_epilogue_assembly[] = {
    "fmin rf14, rf29, rf3 ; nop",
    "fmin rf15, rf30, rf3 ; nop",
    "fmin rf16, rf31, rf3 ; nop",
    "stvpmv 4, rf11 ; nop", /* s */
    "stvpmv 5, rf12 ; nop", /* t */
    "stvpmv 6, rf14 ; nop", /* lit colour r */
    "stvpmv 7, rf15 ; nop", /* lit colour g */
    "stvpmv 8, rf16 ; nop", /* lit colour b */
    "stvpmv 9, rf17 ; nop", /* alpha */
    "vpmwt -              ; nop",
    "nop                  ; nop ; thrsw",
    "nop                  ; nop",
    "nop                  ; nop",
};


/*
 * COLOUR MATERIAL ON THE MULTI-LIGHT TIERS: each light's terms are K0 + K1 * C (light.c), so after each
 * light block g_lit_n_cm_light_assembly adds att x (K1 ambient + K1 diffuse x NL + K1 specular x s) x C,
 * the block leaving att in r3, NL in rf22 and s in r4; g_lit_n_cm_end_assembly then adds the base colour's
 * and alpha's K1 halves x C. No register is free across the blocks, so C is read from the VPM each time
 * (rf19-21, rf23), from rows only the epilogue writes: the shape's g_lit_n_cm_colour array. Uniforms: nine
 * after each light's (K1 ambient, diffuse, specular, r g b each), four after the last (base r g b, alpha).
 */
static const char* g_lit_n_cm_colour_c6[] = {
    "ldvpmv_in rf19, 6 ; nop",
    "ldvpmv_in rf20, 7 ; nop",
    "ldvpmv_in rf21, 8 ; nop",
    "ldvpmv_in rf23, 9 ; nop",
};
static const char* g_lit_n_cm_colour_c8[] = {
    "ldvpmv_in rf19, 8 ; nop",
    "ldvpmv_in rf20, 9 ; nop",
    "ldvpmv_in rf21, 10 ; nop",
    "ldvpmv_in rf23, 11 ; nop",
};
static const char* g_lit_n_cm_colour_c9[] = {
    "ldvpmv_in rf19, 9 ; nop",
    "ldvpmv_in rf20, 10 ; nop",
    "ldvpmv_in rf21, 11 ; nop",
    "ldvpmv_in rf23, 12 ; nop",
};
static const char* g_lit_n_cm_colour_c10[] = {
    "ldvpmv_in rf19, 10 ; nop",
    "ldvpmv_in rf20, 11 ; nop",
    "ldvpmv_in rf21, 12 ; nop",
    "ldvpmv_in rf23, 13 ; nop",
};
static const char* g_lit_n_cm_light_assembly[] = {
    "nop ; nop ; ldunif", /* r5 <- K1 ambient r */
    "or rf0, r5, r5 ; nop ; ldunif", /* r5 <- K1 ambient g */
    "or rf1, r5, r5 ; nop ; ldunif", /* r5 <- K1 ambient b */
    "or rf2, r5, r5 ; nop ; ldunif", /* r5 <- K1 diffuse r */
    "nop ; fmul r0, r5, rf22 ; ldunif", /* r5 <- K1 diffuse g */
    "fadd rf0, rf0, r0 ; fmul r1, r5, rf22 ; ldunif", /* r5 <- K1 diffuse b */
    "fadd rf1, rf1, r1 ; fmul r2, r5, rf22 ; ldunif", /* r5 <- K1 specular r */
    "fadd rf2, rf2, r2 ; fmul r0, r5, r4 ; ldunif", /* r5 <- K1 specular g */
    "fadd rf0, rf0, r0 ; fmul r1, r5, r4 ; ldunif", /* r5 <- K1 specular b */
    "fadd rf1, rf1, r1 ; fmul r2, r5, r4",
    "fadd rf2, rf2, r2 ; fmul r0, rf0, r3", /* att x K1 r */
    "nop ; fmul r0, r0, rf19", /* x C r */
    "fadd rf29, rf29, r0 ; fmul r1, rf1, r3",
    "nop ; fmul r1, r1, rf20",
    "fadd rf30, rf30, r1 ; fmul r2, rf2, r3",
    "nop ; fmul r2, r2, rf21",
    "fadd rf31, rf31, r2 ; nop",
};

static const char* g_lit_n_cm_end_assembly[] = {
    "nop ; nop ; ldunif", /* r5 <- K1 base r */
    "nop ; fmul r0, r5, rf19 ; ldunif", /* r5 <- K1 base g */
    "fadd rf29, rf29, r0 ; fmul r1, r5, rf20 ; ldunif", /* r5 <- K1 base b */
    "fadd rf30, rf30, r1 ; fmul r2, r5, rf21 ; ldunif", /* r5 <- K1 alpha */
    "fadd rf31, rf31, r2 ; fmul r0, r5, rf23",
    "fadd rf17, rf17, r0 ; nop",
};


/*
 * MiniGLV3D orchestrator, replacing rpiv3d.library's v3d_assemble():
 * same per-instruction assemble/pack loop then whole-sequence validate,
 * adapted to write into a caller-provided V3DAssembledShader* instead of
 * static file-scope buffers.
 */
#include "../include/v3d_shader_assembler.h"
#include <exec/memory.h>
#include <proto/exec.h>

/*
 * Never stack-locals -- struct v3d_qpu_instr is 88 bytes, so the validator's
 * V3D_SHADER_MAX_INSTRUCTIONS-entry scratch would be 90,112 bytes of stack,
 * plus another ~126 bytes for the per-iteration struct
 * v3d_qpu_assemble_arguments below. That much stack overflows and corrupts
 * memory, which is why rpiv3d.library's own v3d_assemble() used static
 * file-scope buffers.
 *
 * The scratch and the pool (the packed code of every variant, end to end) are
 * allocated by v3d_assemble_builtin_shaders; the scratch is freed as soon as
 * the last shader is validated, the pool by v3d_free_builtin_shaders once
 * gl_EnsureShaders has copied the code to the GPU. The pointers are static,
 * which is safe because gl_EnsureShaders holds a semaphore around assembly,
 * upload and free (draw.c, d_ShaderLock): never nested or concurrent, also
 * with several programs drawing for the first time at once. The "object,
 * not global" rule this deviates from is about STATE other code observes
 * across calls (V3DTexture, V3DContext).
 */
static struct v3d_qpu_instr* unpackedInstructions;   /* V3D_SHADER_MAX_INSTRUCTIONS entries */
static v3d_qpu_instruction*  s_pool;                 /* V3D_SHADER_POOL_INSTRUCTIONS entries */
static int                   s_pool_used;
static struct v3d_qpu_assemble_arguments assembleArguments;

/*
 * WHAT FAILED, and the entry point that assembles one shader for a caller --
 * BOTH EXIST ONLY FOR shader_assembler_test, so the driver does not carry them.
 *
 * The test links the no-logging archive, where D() is gone, so a failure there
 * has nothing to name; and it assembles the textured fragment shader itself,
 * that shader not being one the driver carries. In the library the recording
 * alone would cost 2.4KB of text -- v3d_assemble_shader is exported, so it is
 * emitted in full and inlines the whole assemble path.
 *
 * The demo build script's --assembler-report option compiles THIS FILE again with
 * MGLV3D_ASSEMBLE_REPORT and links that object ahead of the archive, so the test
 * gets both and the library gets neither.
 */
#ifdef MGLV3D_ASSEMBLE_REPORT

const char* v3d_assemble_error_shader;
const char* v3d_assemble_error_what;
const char* v3d_assemble_error_text;
int         v3d_assemble_error_index = -1;

int         v3d_assemble_report_all;
int         v3d_assemble_failures;
const char* v3d_assemble_failed_name[V3D_ASSEMBLE_MAX_FAILURES];
const char* v3d_assemble_failed_what[V3D_ASSEMBLE_MAX_FAILURES];
const char* v3d_assemble_failed_text[V3D_ASSEMBLE_MAX_FAILURES];
int         v3d_assemble_failed_index[V3D_ASSEMBLE_MAX_FAILURES];

/* Returns TRUE to carry on to the next shader, FALSE to stop here. */
static int v3d_assemble_note_failure(void)
{
    if (v3d_assemble_failures < V3D_ASSEMBLE_MAX_FAILURES)
    {
        v3d_assemble_failed_name[v3d_assemble_failures]  = v3d_assemble_error_shader;
        v3d_assemble_failed_what[v3d_assemble_failures]  = v3d_assemble_error_what;
        v3d_assemble_failed_text[v3d_assemble_failures]  = v3d_assemble_error_text;
        v3d_assemble_failed_index[v3d_assemble_failures] = v3d_assemble_error_index;
    }
    v3d_assemble_failures++;
    return v3d_assemble_report_all;
}

#define NOTE_FAILURE(n, what, text, idx) \
    do { v3d_assemble_error_shader = (n);    v3d_assemble_error_what  = (what); \
         v3d_assemble_error_text   = (text); v3d_assemble_error_index = (idx); } while (0)

#else
#define NOTE_FAILURE(n, what, text, idx) do { } while (0)
#endif

static int v3d_assemble_into(struct v3d_device_info* devinfo, const char* name,
                             const char** assemblyLines, int numAssemblyLines,
                             v3d_qpu_instruction* outInstructions, int capacity,
                             int* outNumInstructions)
{
    struct v3d_qpu_validate_result validateResults;
    int assemblyLine;
    int numInstructions = 0;

    *outNumInstructions = 0;

    for (assemblyLine = 0; assemblyLine < numAssemblyLines; ++assemblyLine)
    {
        v3d_uint32 numCharactersRead;

        memset(&assembleArguments, 0, sizeof(assembleArguments));
        assembleArguments.devinfo = *devinfo;
        assembleArguments.assembly = assemblyLines[assemblyLine];

        numCharactersRead = v3d_qpu_assemble(&assembleArguments);
        if (!numCharactersRead)
        {
            D(("v3d_assemble_one_shader: failed to assemble %s instruction [%ld] column %ld: %s\n'%s'\n",
               name, (LONG)assemblyLine, (LONG)assembleArguments.errorAtOffset,
               assembleArguments.errorMessage, assembleArguments.assembly));
            NOTE_FAILURE(name, assembleArguments.errorMessage,
                         assembleArguments.assembly, assemblyLine);
            return FALSE;
        }

        if (numInstructions >= capacity)
        {
            D(("v3d_assemble_into: %s ran out of space (%ld instructions: the per-shader maximum or what is left of the pool)\n",
               name, (LONG)capacity));
            NOTE_FAILURE(name, "ran out of space", assemblyLines[assemblyLine], assemblyLine);
            return FALSE;
        }

        unpackedInstructions[numInstructions] = assembleArguments.instruction;

        if (!v3d_qpu_instr_pack(devinfo, &assembleArguments.instruction, &outInstructions[numInstructions]))
        {
            D(("v3d_assemble_one_shader: failed to pack %s instruction [%ld]\n'%s'\n",
               name, (LONG)assemblyLine, assembleArguments.assembly));
            NOTE_FAILURE(name, "failed to pack -- the encoding refused it",
                         assembleArguments.assembly, assemblyLine);
            return FALSE;
        }

        ++numInstructions;
    }

    *outNumInstructions = numInstructions;

    memset(&validateResults, 0, sizeof(validateResults));
    if (!v3d_qpu_validate(devinfo, unpackedInstructions, numInstructions, &validateResults))
    {
        D(("v3d_assemble_one_shader: validation error in %s at instruction [%ld]: %s\n'%s'\n",
           name, (LONG)validateResults.errorInstructionIndex, validateResults.errorMessage,
           assemblyLines[validateResults.errorInstructionIndex]));
        NOTE_FAILURE(name, validateResults.errorMessage,
                     assemblyLines[validateResults.errorInstructionIndex],
                     validateResults.errorInstructionIndex);
        return FALSE;
    }

    return TRUE;
}

/*
 * One shader, into the pool after the ones before it. Its capacity is the
 * one-shader cap or what the pool has left, whichever is less: these are the
 * ASSEMBLER's buffers rather than GPU slot sizes (the GPU copy is packed end
 * to end too), so a longer shader costs bytes, not a neighbour. Overrunning
 * either fails loudly at init, caught by shader_assembler_test.
 */
/*
 * GL_ADD on unit 0 under the alpha test, flat textured. Each compare
 * function's textured alpha-test shader with its colour modulation -- the five
 * instructions from the first colour uniform read to the threshold read --
 * replaced by g_fragment_shader_textured_colormod_envadd_assembly's GL_ADD
 * combine. The combine reads the same four colour words and then the
 * threshold, so the uniform stream draw.c writes for the alpha-test family is
 * unchanged, and the discard block and the pass-through Z write that follow
 * are the source shader's own. The fmins land after the threshold read, three
 * instructions before the compare, which reads only rf10 and rf15.
 */
static const char* g_envadd_alphatest_combine[] = {
    "or rf11, 0x3f800000, 0x3f800000 ; nop",
    "nop ; nop ; ldunifrf.rf5",
    "fadd rf7, rf5, rf4.l ; nop ; ldunifrf.rf5",
    "fadd rf8, rf5, rf4.h ; nop ; ldunifrf.rf5",
    "fadd rf9, rf5, rf3.l ; nop ; ldunifrf.rf24",
    "nop ; fmul rf10, rf3.h, rf24 ; ldunifrf.rf15",
    "fmin rf7, rf7, rf11 ; nop",
    "fmin rf8, rf8, rf11 ; nop",
    "fmin rf9, rf9, rf11 ; nop",
};

static int v3d_assemble_one_shader(struct v3d_device_info* devinfo, const char* name,
                                    const char** assemblyLines, int numAssemblyLines,
                                    V3DAssembledShader* out);

/* strstr, which the library's runtime (-nostdlib) does not have. */
static int v3d_line_has(const char* s, const char* sub)
{
    const char *p, *q;

    for (; *s; s++)
    {
        for (p = s, q = sub; *q && *p == *q; p++, q++)
            ;
        if (*q == 0)
            return 1;
    }
    return 0;
}

static int v3d_assemble_envadd_alphatest(struct v3d_device_info* devinfo, const char* name,
                                         const char** src, int nsrc, V3DAssembledShader* out)
{
    const char* buf[96];
    int i, j, a = -1, b = -1, n = 0;
    int nc = (int)V3D_ARRAY_SIZE(g_envadd_alphatest_combine);

    for (i = 0; i < nsrc; i++)
    {
        if (a < 0 && v3d_line_has(src[i], "ldunifrf.rf5"))
            a = i;
        if (a >= 0 && v3d_line_has(src[i], "ldunifrf.rf15"))
        {
            b = i;
            break;
        }
    }
    if (a < 0 || b < 0 || b - a != 4 || nsrc - 5 + nc > (int)V3D_ARRAY_SIZE(buf))
    {
        /* The source shader lacks the shape this splice keys on. Its own
         * code goes into the slot instead: the same uniform stream, so
         * GL_ADD under the alpha test draws as GL_MODULATE -- where failing
         * here would fail every shader and drop every draw. */
        E(("v3d_assemble_envadd_alphatest: %s: splice pattern not found, drawn as GL_MODULATE\n", name));
        return v3d_assemble_one_shader(devinfo, name, src, nsrc, out);
    }
    for (i = 0; i < a; i++)
        buf[n++] = src[i];
    for (j = 0; j < nc; j++)
        buf[n++] = g_envadd_alphatest_combine[j];
    for (i = b + 1; i < nsrc; i++)
        buf[n++] = src[i];
    return v3d_assemble_one_shader(devinfo, name, buf, n, out);
}

/*
 * The smooth textured shape: g_fragment_shader_textured_smooth_envadd_assembly
 * up to its colour writes, then the threshold read and the rest of the smooth
 * alpha-test shader src from just after its own threshold read -- the discard
 * block, the pass-through Z write, the colour writes. The smooth GL_ADD shader
 * reads no uniform, so the stream is the alpha-test family's: the threshold
 * and the TLB word. rf10 (the alpha) is written four instructions before the
 * compare; rf15 the instruction before, as in the source shaders.
 */
static int v3d_assemble_smooth_envadd_alphatest(struct v3d_device_info* devinfo, const char* name,
                                                const char** add, int nadd,
                                                const char** src, int nsrc, V3DAssembledShader* out)
{
    const char* buf[96];
    int i, a = -1, b = -1, n = 0;

    for (i = 0; i < nadd; i++)
        if (v3d_line_has(add[i], "vfpack tlb"))
        {
            a = i;
            break;
        }
    for (i = 0; i < nsrc; i++)
        if (v3d_line_has(src[i], "ldunifrf.rf15"))
        {
            b = i;
            break;
        }
    if (a < 0 || b < 0 || a + 1 + (nsrc - b - 1) > (int)V3D_ARRAY_SIZE(buf))
    {
        /* As in v3d_assemble_envadd_alphatest: the plain smooth alpha-test
         * shader instead (same stream), GL_ADD drawn as GL_MODULATE. */
        E(("v3d_assemble_smooth_envadd_alphatest: %s: splice pattern not found, drawn as GL_MODULATE\n", name));
        return v3d_assemble_one_shader(devinfo, name, src, nsrc, out);
    }
    for (i = 0; i < a; i++)
        buf[n++] = add[i];
    buf[n++] = "nop ; nop ; ldunifrf.rf15";
    for (i = b + 1; i < nsrc; i++)
        buf[n++] = src[i];
    return v3d_assemble_one_shader(devinfo, name, buf, n, out);
}

static int v3d_assemble_one_shader(struct v3d_device_info* devinfo, const char* name,
                                    const char** assemblyLines, int numAssemblyLines,
                                    V3DAssembledShader* out)
{
    int capacity = V3D_SHADER_POOL_INSTRUCTIONS - s_pool_used;

    if (capacity > V3D_SHADER_MAX_INSTRUCTIONS)
        capacity = V3D_SHADER_MAX_INSTRUCTIONS;
    out->instructions = s_pool + s_pool_used;
    if (v3d_assemble_into(devinfo, name, assemblyLines, numAssemblyLines,
                          out->instructions, capacity, &out->numInstructions))
    {
        s_pool_used += out->numInstructions;
        return TRUE;
    }
    out->numInstructions = 0;

#ifdef MGLV3D_ASSEMBLE_REPORT
    /* Record it, and say whether to carry on: the test wants every failure. */
    return v3d_assemble_note_failure();
#else
    return FALSE;
#endif
}

/* The pool and the validator's scratch, if not there yet. FALSE: no memory. */
static int v3d_assemble_buffers(V3DDevice* device)
{
    struct ExecBase* const SysBase = device->sysbase;

    if (s_pool == NULL)
    {
        s_pool = (v3d_qpu_instruction*)AllocVec(V3D_SHADER_POOL_INSTRUCTIONS * sizeof(v3d_qpu_instruction), MEMF_ANY);
        s_pool_used = 0;
    }
    if (unpackedInstructions == NULL)
        unpackedInstructions = (struct v3d_qpu_instr*)AllocVec(V3D_SHADER_MAX_INSTRUCTIONS * sizeof(struct v3d_qpu_instr), MEMF_ANY);
    if (s_pool == NULL || unpackedInstructions == NULL)
    {
        D(("v3d_assemble_buffers: no memory for the shader pool or the scratch\n"));
        return FALSE;
    }
    return TRUE;
}

static void v3d_free_scratch(V3DDevice* device)
{
    struct ExecBase* const SysBase = device->sysbase;

    if (unpackedInstructions != NULL)
        FreeVec(unpackedInstructions);
    unpackedInstructions = NULL;
}

#ifdef MGLV3D_ASSEMBLE_REPORT
/*
 * v3d_assemble_one_shader for a shader the driver does not carry.
 * shader_assembler_test assembles the textured fragment shader this way: its
 * machine code is the only checked-in ground truth we have (straight from
 * rpiv3d.library), but no selector reaches it, so it lives with the test
 * instead of in the driver.
 *
 * The code lands in the pool, as the built-in shaders' code does, so the
 * caller frees the pool (and the scratch) with v3d_free_builtin_shaders -- and
 * must not call v3d_assemble_builtin_shaders before it is done with `out`,
 * which frees the pool first.
 */
int v3d_assemble_shader(V3DDevice* device, const char* name,
                        const char** assemblyLines, int numAssemblyLines,
                        V3DAssembledShader* out)
{
    if (!v3d_assemble_buffers(device))
        return FALSE;
    return v3d_assemble_one_shader(&device->deviceInfo, name,
                                   assemblyLines, numAssemblyLines, out);
}
#endif


/*
 * A multi-light shader: `base`'s code up to `stop` (its first lighting
 * instruction), the multi-light tail, `lights` light blocks and `epi`, laid
 * out as one line list and assembled like any other shader. `stop` is looked
 * up rather than counted, so the eye-space part follows the one-light shader
 * it is taken from; if it is not there, the shader fails loudly at init.
 * `kind` picks the tail and light block: 0 the plain ones, 1 the spot ones, 2
 * the local-viewer ones. v3d_assemble_multilight_pre puts `pre` between the
 * base's part and the tail and, given `cm` (a g_lit_n_cm_colour array),
 * colour material's K1 half after each light block and its end after the last.
 */
static const char* s_splice[V3D_SHADER_MAX_INSTRUCTIONS];

/* The library links without a C library, so no strcmp. */
static int v3d_same_line(const char* a, const char* b)
{
    while (*a && *a == *b) { a++; b++; }
    return *a == *b;
}

static int v3d_assemble_multilight_pre(struct v3d_device_info* devinfo, const char* name,
                                       const char** base, int nbase, const char* stop,
                                       const char** pre, int npre,
                                       const char** epi, int nepi, int lights, int kind,
                                       const char** cm, V3DAssembledShader* out)
{
    const char** tail = (kind == 2) ? g_lit_n_local_tail_assembly
                                    : (kind ? g_lit_n_spot_tail_assembly : g_lit_n_tail_assembly);
    const char** block = (kind == 2) ? g_lit_n_local_light_assembly
                                     : (kind ? g_lit_n_spot_light_assembly : g_lit_n_light_assembly);
    int ntail = (kind == 2) ? (int)V3D_ARRAY_SIZE(g_lit_n_local_tail_assembly)
                            : (kind ? (int)V3D_ARRAY_SIZE(g_lit_n_spot_tail_assembly) : (int)V3D_ARRAY_SIZE(g_lit_n_tail_assembly));
    int nblock = (kind == 2) ? (int)V3D_ARRAY_SIZE(g_lit_n_local_light_assembly)
                             : (kind ? (int)V3D_ARRAY_SIZE(g_lit_n_spot_light_assembly) : (int)V3D_ARRAY_SIZE(g_lit_n_light_assembly));
    int ncm = cm ? 3 + (int)V3D_ARRAY_SIZE(g_lit_n_cm_light_assembly) : 0;
    int nend = cm ? 4 + (int)V3D_ARRAY_SIZE(g_lit_n_cm_end_assembly) : 0;
    int at, n = 0, i, k;

    for (at = 0; at < nbase; at++)
        if (v3d_same_line(base[at], stop))
            break;
    if (at == nbase || at + npre + ntail + lights * (nblock + ncm) + nend + nepi > V3D_SHADER_MAX_INSTRUCTIONS)
    {
        D(("v3d_assemble_multilight: %s: no '%s' in its base shader, or too long\n", name, stop));
        NOTE_FAILURE(name, "the base shader's lighting start was not found, or the shader is too long", stop, at);
#ifdef MGLV3D_ASSEMBLE_REPORT
        return v3d_assemble_note_failure();
#else
        return FALSE;
#endif
    }
    for (i = 0; i < at; i++)
        s_splice[n++] = base[i];
    for (i = 0; i < npre; i++)
        s_splice[n++] = pre[i];
    for (i = 0; i < ntail; i++)
        s_splice[n++] = tail[i];
    for (k = 0; k < lights; k++)
    {
        for (i = 0; i < nblock; i++)
            s_splice[n++] = block[i];
        for (i = 0; cm && i < 3; i++)
            s_splice[n++] = cm[i];
        for (i = 0; cm && i < (int)V3D_ARRAY_SIZE(g_lit_n_cm_light_assembly); i++)
            s_splice[n++] = g_lit_n_cm_light_assembly[i];
    }
    for (i = 0; cm && i < 4; i++)
        s_splice[n++] = cm[i];
    for (i = 0; cm && i < (int)V3D_ARRAY_SIZE(g_lit_n_cm_end_assembly); i++)
        s_splice[n++] = g_lit_n_cm_end_assembly[i];
    for (i = 0; i < nepi; i++)
        s_splice[n++] = epi[i];
    return v3d_assemble_one_shader(devinfo, name, s_splice, n, out);
}

static int v3d_assemble_multilight(struct v3d_device_info* devinfo, const char* name,
                                   const char** base, int nbase, const char* stop,
                                   const char** epi, int nepi, int lights, int kind,
                                   V3DAssembledShader* out)
{
    return v3d_assemble_multilight_pre(devinfo, name, base, nbase, stop, NULL, 0, epi, nepi, lights, kind, NULL, out);
}

/* Where each variant's code is in the pool, and how long it is -- see
 * v3d_shader_assembler.h. Pointers and counts only (8 bytes a variant); the code
 * itself is in the pool, which lives from v3d_assemble_builtin_shaders to
 * v3d_free_builtin_shaders. */
V3DAssembledShader v3d_shader_variants[V3D_MAX_SHADER_VARIANTS];

void v3d_free_builtin_shaders(V3DDevice* device)
{
    struct ExecBase* const SysBase = device->sysbase;

    v3d_free_scratch(device);
    if (s_pool != NULL)
        FreeVec(s_pool);
    s_pool = NULL;
    s_pool_used = 0;
    memset(v3d_shader_variants, 0, sizeof(v3d_shader_variants));
}

static int v3d_assemble_all(V3DDevice* device);

int v3d_assemble_builtin_shaders(V3DDevice* device)
{
    int ok;

    v3d_free_builtin_shaders(device);   /* a pool left by a failed upload, if any */
    if (!v3d_assemble_buffers(device))
    {
        v3d_free_builtin_shaders(device);
        return FALSE;
    }
    ok = v3d_assemble_all(device);
    v3d_free_scratch(device);           /* validation is done */
    D(("v3d_assemble_builtin_shaders: %ld instructions in the pool\n", (LONG)s_pool_used));
    if (!ok)
        v3d_free_builtin_shaders(device);
    return ok;
}

static int v3d_assemble_all(V3DDevice* device)
{
    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex",
                                  g_vertex_shader_assembly, V3D_ARRAY_SIZE(g_vertex_shader_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_TEXTURED]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "coordinate",
                                  g_coordinate_shader_assembly, V3D_ARRAY_SIZE(g_coordinate_shader_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_COORDINATE_TEXTURED]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_beswap",
                                  g_vertex_shader_beswap_assembly, V3D_ARRAY_SIZE(g_vertex_shader_beswap_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_BESWAP]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "coordinate_beswap",
                                  g_coordinate_shader_beswap_assembly, V3D_ARRAY_SIZE(g_coordinate_shader_beswap_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_COORDINATE_BESWAP]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_multitexture_colour",
                                  g_vertex_shader_multitexture_colour_assembly, V3D_ARRAY_SIZE(g_vertex_shader_multitexture_colour_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_MULTITEXTURE_COLOUR]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_multitexture_alphatest_greater",
                                  g_fragment_shader_multitexture_alphatest_greater_assembly,
                                  V3D_ARRAY_SIZE(g_fragment_shader_multitexture_alphatest_greater_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_ALPHATEST_GREATER]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_multitexture_colour_alphatest_greater",
                                  g_fragment_shader_multitexture_colour_alphatest_greater_assembly,
                                  V3D_ARRAY_SIZE(g_fragment_shader_multitexture_colour_alphatest_greater_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_COLOUR_ALPHATEST_GREATER]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured",
                                  g_fragment_shader_untextured_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_fog",
                                  g_fragment_shader_untextured_fog_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_fog_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_alphatest",
                                  g_fragment_shader_untextured_alphatest_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_alphatest_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_smooth",
                                  g_vertex_shader_smooth_assembly, V3D_ARRAY_SIZE(g_vertex_shader_smooth_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_SMOOTH]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth",
                                  g_fragment_shader_untextured_smooth_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_alphatest",
                                  g_fragment_shader_untextured_smooth_alphatest_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_alphatest_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_alphatest_greater",
                                  g_fragment_shader_untextured_smooth_alphatest_greater_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_alphatest_greater_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_GREATER]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_alphatest_less",
                                  g_fragment_shader_untextured_smooth_alphatest_less_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_alphatest_less_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_LESS]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_alphatest_equal",
                                  g_fragment_shader_untextured_smooth_alphatest_equal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_alphatest_equal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_EQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_alphatest_lequal",
                                  g_fragment_shader_untextured_smooth_alphatest_lequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_alphatest_lequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_LEQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_alphatest_notequal",
                                  g_fragment_shader_untextured_smooth_alphatest_notequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_alphatest_notequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_NOTEQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_alphatest_never",
                                  g_fragment_shader_untextured_smooth_alphatest_never_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_alphatest_never_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_NEVER]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_fog_alphatest",
                                  g_fragment_shader_untextured_smooth_fog_alphatest_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_fog_alphatest_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_fog_alphatest_greater",
                                  g_fragment_shader_untextured_smooth_fog_alphatest_greater_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_fog_alphatest_greater_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_GREATER]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_fog_alphatest_less",
                                  g_fragment_shader_untextured_smooth_fog_alphatest_less_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_fog_alphatest_less_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_LESS]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_fog_alphatest_equal",
                                  g_fragment_shader_untextured_smooth_fog_alphatest_equal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_fog_alphatest_equal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_EQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_fog_alphatest_lequal",
                                  g_fragment_shader_untextured_smooth_fog_alphatest_lequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_fog_alphatest_lequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_LEQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_fog_alphatest_notequal",
                                  g_fragment_shader_untextured_smooth_fog_alphatest_notequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_fog_alphatest_notequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_NOTEQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_fog_alphatest_never",
                                  g_fragment_shader_untextured_smooth_fog_alphatest_never_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_fog_alphatest_never_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_NEVER]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_smooth_textured",
                                  g_vertex_shader_smooth_textured_assembly, V3D_ARRAY_SIZE(g_vertex_shader_smooth_textured_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_SMOOTH_TEXTURED]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth",
                                  g_fragment_shader_textured_smooth_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_shader_textured_smooth_envblend",
                                  g_fragment_shader_textured_smooth_envblend_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_envblend_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVBLEND]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_shader_textured_smooth_envadd",
                                  g_fragment_shader_textured_smooth_envadd_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_envadd_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_fog",
                                  g_fragment_shader_textured_fog_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_fog_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_alphatest_greater",
                                  g_fragment_shader_textured_smooth_alphatest_greater_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_alphatest_greater_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_GREATER]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_alphatest",
                                  g_fragment_shader_textured_smooth_alphatest_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_alphatest_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_alphatest",
                                  g_fragment_shader_textured_alphatest_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_alphatest_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_multitexture",
                                  g_vertex_shader_multitexture_assembly, V3D_ARRAY_SIZE(g_vertex_shader_multitexture_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_MULTITEXTURE]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_multitexture",
                                  g_fragment_shader_multitexture_assembly, V3D_ARRAY_SIZE(g_fragment_shader_multitexture_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "coordinate_clipspace",
                                  g_coordinate_shader_clipspace_assembly, V3D_ARRAY_SIZE(g_coordinate_shader_clipspace_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_COORDINATE_CLIPSPACE]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_smooth_textured_clipspace",
                                  g_vertex_shader_smooth_textured_clipspace_assembly, V3D_ARRAY_SIZE(g_vertex_shader_smooth_textured_clipspace_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_SMOOTH_TEXTURED_CLIPSPACE]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_multitexture_decal",
                                  g_fragment_shader_multitexture_decal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_multitexture_decal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_DECAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_multitexture_replace",
                                  g_fragment_shader_multitexture_replace_assembly, V3D_ARRAY_SIZE(g_fragment_shader_multitexture_replace_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_REPLACE]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_multitexture_add",
                                  g_fragment_shader_multitexture_add_assembly, V3D_ARRAY_SIZE(g_fragment_shader_multitexture_add_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_ADD]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_multitexture_add_fog",
                                  g_fragment_shader_multitexture_add_fog_assembly, V3D_ARRAY_SIZE(g_fragment_shader_multitexture_add_fog_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_ADD_FOG]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_alphatest_greater",
                                  g_fragment_shader_untextured_alphatest_greater_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_alphatest_greater_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_GREATER]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_alphatest_greater",
                                  g_fragment_shader_textured_alphatest_greater_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_alphatest_greater_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_GREATER]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_colormod",
                                  g_fragment_shader_textured_colormod_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_colormod_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_shader_textured_colormod_envblend",
                                  g_fragment_shader_textured_colormod_envblend_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_colormod_envblend_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD_ENVBLEND]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_shader_textured_colormod_envadd",
                                  g_fragment_shader_textured_colormod_envadd_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_colormod_envadd_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD_ENVADD]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_shader_textured_colormod_envdecal",
                                  g_fragment_shader_textured_colormod_envdecal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_colormod_envdecal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD_ENVDECAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_shader_textured_smooth_envdecal",
                                  g_fragment_shader_textured_smooth_envdecal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_envdecal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVDECAL]))
        return FALSE;

#define ENVADD_AT(src, name, variant) \
    if (!v3d_assemble_envadd_alphatest(&device->deviceInfo, name, src, V3D_ARRAY_SIZE(src), \
                                       &v3d_shader_variants[variant])) \
        return FALSE;
    ENVADD_AT(g_fragment_shader_textured_alphatest_assembly, "fragment_textured_envadd_alphatest",
              V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST)
    ENVADD_AT(g_fragment_shader_textured_alphatest_greater_assembly, "fragment_textured_envadd_alphatest_greater",
              V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_GREATER)
    ENVADD_AT(g_fragment_shader_textured_alphatest_less_assembly, "fragment_textured_envadd_alphatest_less",
              V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_LESS)
    ENVADD_AT(g_fragment_shader_textured_alphatest_equal_assembly, "fragment_textured_envadd_alphatest_equal",
              V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_EQUAL)
    ENVADD_AT(g_fragment_shader_textured_alphatest_lequal_assembly, "fragment_textured_envadd_alphatest_lequal",
              V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_LEQUAL)
    ENVADD_AT(g_fragment_shader_textured_alphatest_notequal_assembly, "fragment_textured_envadd_alphatest_notequal",
              V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_NOTEQUAL)
    ENVADD_AT(g_fragment_shader_textured_alphatest_never_assembly, "fragment_textured_envadd_alphatest_never",
              V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_NEVER)
#undef ENVADD_AT

#define SENVADD_AT(src, name, variant) \
    if (!v3d_assemble_smooth_envadd_alphatest(&device->deviceInfo, name, \
            g_fragment_shader_textured_smooth_envadd_assembly, \
            V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_envadd_assembly), \
            src, V3D_ARRAY_SIZE(src), &v3d_shader_variants[variant])) \
        return FALSE;
    SENVADD_AT(g_fragment_shader_textured_smooth_alphatest_assembly, "fragment_textured_smooth_envadd_alphatest",
               V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST)
    SENVADD_AT(g_fragment_shader_textured_smooth_alphatest_greater_assembly, "fragment_textured_smooth_envadd_alphatest_greater",
               V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_GREATER)
    SENVADD_AT(g_fragment_shader_textured_smooth_alphatest_less_assembly, "fragment_textured_smooth_envadd_alphatest_less",
               V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_LESS)
    SENVADD_AT(g_fragment_shader_textured_smooth_alphatest_equal_assembly, "fragment_textured_smooth_envadd_alphatest_equal",
               V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_EQUAL)
    SENVADD_AT(g_fragment_shader_textured_smooth_alphatest_lequal_assembly, "fragment_textured_smooth_envadd_alphatest_lequal",
               V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_LEQUAL)
    SENVADD_AT(g_fragment_shader_textured_smooth_alphatest_notequal_assembly, "fragment_textured_smooth_envadd_alphatest_notequal",
               V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_NOTEQUAL)
    SENVADD_AT(g_fragment_shader_textured_smooth_alphatest_never_assembly, "fragment_textured_smooth_envadd_alphatest_never",
               V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_NEVER)
#undef SENVADD_AT

    /* Remaining alpha_func variants: 5 comparison functions x
     * the same 3 shapes the GEQUAL/GREATER families already use. Every
     * enum entry must be registered here or v3d_shader_variants[] stays
     * all-zero for it and the GPU executes a slot of zeroed instructions. */
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_alphatest_less",
                                  g_fragment_shader_untextured_alphatest_less_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_alphatest_less_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_LESS]))
        return FALSE;
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_alphatest_less",
                                  g_fragment_shader_textured_alphatest_less_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_alphatest_less_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_LESS]))
        return FALSE;
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_alphatest_less",
                                  g_fragment_shader_textured_smooth_alphatest_less_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_alphatest_less_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_LESS]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_alphatest_lequal",
                                  g_fragment_shader_untextured_alphatest_lequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_alphatest_lequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_LEQUAL]))
        return FALSE;
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_alphatest_lequal",
                                  g_fragment_shader_textured_alphatest_lequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_alphatest_lequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_LEQUAL]))
        return FALSE;
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_alphatest_lequal",
                                  g_fragment_shader_textured_smooth_alphatest_lequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_alphatest_lequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_LEQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_alphatest_equal",
                                  g_fragment_shader_untextured_alphatest_equal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_alphatest_equal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_EQUAL]))
        return FALSE;
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_alphatest_equal",
                                  g_fragment_shader_textured_alphatest_equal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_alphatest_equal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_EQUAL]))
        return FALSE;
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_alphatest_equal",
                                  g_fragment_shader_textured_smooth_alphatest_equal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_alphatest_equal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_EQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_alphatest_notequal",
                                  g_fragment_shader_untextured_alphatest_notequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_alphatest_notequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_NOTEQUAL]))
        return FALSE;
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_alphatest_notequal",
                                  g_fragment_shader_textured_alphatest_notequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_alphatest_notequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_NOTEQUAL]))
        return FALSE;
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_alphatest_notequal",
                                  g_fragment_shader_textured_smooth_alphatest_notequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_alphatest_notequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_NOTEQUAL]))
        return FALSE;

    /* Combined fog + alpha test, 14 variants. */
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_fog_alphatest",
                                  g_fragment_shader_untextured_fog_alphatest_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_fog_alphatest_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_fog_alphatest",
                                  g_fragment_shader_textured_fog_alphatest_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_fog_alphatest_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_fog_alphatest_greater",
                                  g_fragment_shader_untextured_fog_alphatest_greater_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_fog_alphatest_greater_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_GREATER]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_fog_alphatest_greater",
                                  g_fragment_shader_textured_fog_alphatest_greater_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_fog_alphatest_greater_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_GREATER]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_fog_alphatest_less",
                                  g_fragment_shader_untextured_fog_alphatest_less_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_fog_alphatest_less_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_LESS]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_fog_alphatest_less",
                                  g_fragment_shader_textured_fog_alphatest_less_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_fog_alphatest_less_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_LESS]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_fog_alphatest_equal",
                                  g_fragment_shader_untextured_fog_alphatest_equal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_fog_alphatest_equal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_EQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_fog_alphatest_equal",
                                  g_fragment_shader_textured_fog_alphatest_equal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_fog_alphatest_equal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_EQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_fog_alphatest_lequal",
                                  g_fragment_shader_untextured_fog_alphatest_lequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_fog_alphatest_lequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_LEQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_fog_alphatest_lequal",
                                  g_fragment_shader_textured_fog_alphatest_lequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_fog_alphatest_lequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_LEQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_fog_alphatest_notequal",
                                  g_fragment_shader_untextured_fog_alphatest_notequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_fog_alphatest_notequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_NOTEQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_fog_alphatest_notequal",
                                  g_fragment_shader_textured_fog_alphatest_notequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_fog_alphatest_notequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_NOTEQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_fog_alphatest_never",
                                  g_fragment_shader_untextured_fog_alphatest_never_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_fog_alphatest_never_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_NEVER]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_fog_alphatest_never",
                                  g_fragment_shader_textured_fog_alphatest_never_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_fog_alphatest_never_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_NEVER]))
        return FALSE;

    /* Smooth fog, 9 variants. */
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_fog",
                                  g_fragment_shader_untextured_smooth_fog_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_fog_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_fog",
                                  g_fragment_shader_textured_smooth_fog_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_fog_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_fog_alphatest",
                                  g_fragment_shader_textured_smooth_fog_alphatest_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_fog_alphatest_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_fog_alphatest_greater",
                                  g_fragment_shader_textured_smooth_fog_alphatest_greater_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_fog_alphatest_greater_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_GREATER]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_fog_alphatest_less",
                                  g_fragment_shader_textured_smooth_fog_alphatest_less_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_fog_alphatest_less_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_LESS]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_fog_alphatest_equal",
                                  g_fragment_shader_textured_smooth_fog_alphatest_equal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_fog_alphatest_equal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_EQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_fog_alphatest_lequal",
                                  g_fragment_shader_textured_smooth_fog_alphatest_lequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_fog_alphatest_lequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_LEQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_fog_alphatest_notequal",
                                  g_fragment_shader_textured_smooth_fog_alphatest_notequal_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_fog_alphatest_notequal_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_NOTEQUAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_fog_alphatest_never",
                                  g_fragment_shader_textured_smooth_fog_alphatest_never_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_fog_alphatest_never_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_NEVER]))
        return FALSE;

    /* Multitexture fog, 3 variants. */
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_multitexture_fog",
                                  g_fragment_shader_multitexture_fog_assembly, V3D_ARRAY_SIZE(g_fragment_shader_multitexture_fog_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_FOG]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_multitexture_decal_fog",
                                  g_fragment_shader_multitexture_decal_fog_assembly, V3D_ARRAY_SIZE(g_fragment_shader_multitexture_decal_fog_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_DECAL_FOG]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_multitexture_replace_fog",
                                  g_fragment_shader_multitexture_replace_fog_assembly, V3D_ARRAY_SIZE(g_fragment_shader_multitexture_replace_fog_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_REPLACE_FOG]))
        return FALSE;

    /* The two LIT VERTEX shaders, code slots 64 and 65. They are registered
     * among the fragment shaders, which is placement and nothing more: a code
     * slot is type-agnostic, so draw.c's two independent code addresses decide
     * what a slot holds. */
    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_lit",
                                  g_vertex_shader_lit_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_shader_lit_colormaterial",
                                  g_vertex_shader_lit_colormaterial_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_colormaterial_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_COLORMATERIAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_lit_textured_sepspec",
                                  g_vertex_shader_lit_textured_sepspec_assembly,
                                  V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_sepspec_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_SEPSPEC]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_sepspec",
                                  g_fragment_shader_textured_smooth_sepspec_assembly,
                                  V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_sepspec_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_SEPSPEC]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_lit_textured",
                                  g_vertex_shader_lit_textured_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_shader_lit_textured_colormaterial",
                                  g_vertex_shader_lit_textured_colormaterial_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_colormaterial_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_COLORMATERIAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_lit_realw",
                                  g_vertex_shader_lit_realw_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_realw_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_REALW]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_shader_lit_realw_colormaterial",
                                  g_vertex_shader_lit_realw_colormaterial_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_realw_colormaterial_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_REALW_COLORMATERIAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_lit_multitexture",
                                  g_vertex_shader_lit_multitexture_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_multitexture_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_shader_lit_multitexture_colormaterial",
                                  g_vertex_shader_lit_multitexture_colormaterial_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_multitexture_colormaterial_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_COLORMATERIAL]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_lit_multitexture",
                                  g_fragment_shader_lit_multitexture_assembly, V3D_ARRAY_SIZE(g_fragment_shader_lit_multitexture_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_LIT_MULTITEXTURE]))
        return FALSE;

    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_alphatest_never",
                                  g_fragment_shader_untextured_alphatest_never_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_alphatest_never_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_NEVER]))
        return FALSE;
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_alphatest_never",
                                  g_fragment_shader_textured_alphatest_never_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_alphatest_never_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_NEVER]))
        return FALSE;
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_alphatest_never",
                                  g_fragment_shader_textured_smooth_alphatest_never_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_alphatest_never_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_NEVER]))
        return FALSE;

    /* Smooth points, slots 110..113. */
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_point_smooth",
                                  g_fragment_shader_untextured_point_smooth_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_point_smooth_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_POINT_SMOOTH]))
        return FALSE;
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_untextured_smooth_point_smooth",
                                  g_fragment_shader_untextured_smooth_point_smooth_assembly, V3D_ARRAY_SIZE(g_fragment_shader_untextured_smooth_point_smooth_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_POINT_SMOOTH]))
        return FALSE;
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_point_smooth",
                                  g_fragment_shader_textured_point_smooth_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_point_smooth_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_POINT_SMOOTH]))
        return FALSE;
    if (!v3d_assemble_one_shader(&device->deviceInfo, "fragment_textured_smooth_point_smooth",
                                  g_fragment_shader_textured_smooth_point_smooth_assembly, V3D_ARRAY_SIZE(g_fragment_shader_textured_smooth_point_smooth_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_POINT_SMOOTH]))
        return FALSE;

    /* The multi-light vertex shaders (VERTEX_LIT_N2 .. _TEXTURED_N8): 2, 4 and 8 lights,
     * untextured then textured (draw.c's d_LitTier picks one). */
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_n2",
                                 g_vertex_shader_lit_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_assembly), "fsub rf18, rf3, rf3 ; nop",
                                 g_lit_n_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_epilogue_assembly), 2, 0,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_N2]))
        return FALSE;
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_n4",
                                 g_vertex_shader_lit_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_assembly), "fsub rf18, rf3, rf3 ; nop",
                                 g_lit_n_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_epilogue_assembly), 4, 0,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_N4]))
        return FALSE;
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_n8",
                                 g_vertex_shader_lit_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_assembly), "fsub rf18, rf3, rf3 ; nop",
                                 g_lit_n_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_epilogue_assembly), 8, 0,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_N8]))
        return FALSE;
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_textured_n2",
                                 g_vertex_shader_lit_textured_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_assembly), "fsub rf22, rf3, rf3 ; nop",
                                 g_lit_n_textured_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_textured_epilogue_assembly), 2, 0,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_N2]))
        return FALSE;
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_textured_n4",
                                 g_vertex_shader_lit_textured_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_assembly), "fsub rf22, rf3, rf3 ; nop",
                                 g_lit_n_textured_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_textured_epilogue_assembly), 4, 0,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_N4]))
        return FALSE;
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_textured_n8",
                                 g_vertex_shader_lit_textured_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_assembly), "fsub rf22, rf3, rf3 ; nop",
                                 g_lit_n_textured_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_textured_epilogue_assembly), 8, 0,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_N8]))
        return FALSE;

    /* Their spot twins (VERTEX_LIT_SPOT_N2 .. _TEXTURED_SPOT_N8), for a draw with a spot light. */
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_spot_n2",
                                 g_vertex_shader_lit_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_assembly), "fsub rf18, rf3, rf3 ; nop",
                                 g_lit_n_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_epilogue_assembly), 2, 1,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_SPOT_N2]))
        return FALSE;
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_spot_n4",
                                 g_vertex_shader_lit_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_assembly), "fsub rf18, rf3, rf3 ; nop",
                                 g_lit_n_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_epilogue_assembly), 4, 1,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_SPOT_N4]))
        return FALSE;
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_spot_n8",
                                 g_vertex_shader_lit_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_assembly), "fsub rf18, rf3, rf3 ; nop",
                                 g_lit_n_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_epilogue_assembly), 8, 1,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_SPOT_N8]))
        return FALSE;
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_textured_spot_n2",
                                 g_vertex_shader_lit_textured_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_assembly), "fsub rf22, rf3, rf3 ; nop",
                                 g_lit_n_textured_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_textured_epilogue_assembly), 2, 1,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_SPOT_N2]))
        return FALSE;
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_textured_spot_n4",
                                 g_vertex_shader_lit_textured_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_assembly), "fsub rf22, rf3, rf3 ; nop",
                                 g_lit_n_textured_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_textured_epilogue_assembly), 4, 1,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_SPOT_N4]))
        return FALSE;
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_textured_spot_n8",
                                 g_vertex_shader_lit_textured_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_assembly), "fsub rf22, rf3, rf3 ; nop",
                                 g_lit_n_textured_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_textured_epilogue_assembly), 8, 1,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_SPOT_N8]))
        return FALSE;

    /* Their local-viewer twins (VERTEX_LIT_LOCAL_N2 .. _TEXTURED_LOCAL_N8), for a draw under GL_LIGHT_MODEL_LOCAL_VIEWER. */
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_local_n2",
                                 g_vertex_shader_lit_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_assembly), "fsub rf18, rf3, rf3 ; nop",
                                 g_lit_n_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_epilogue_assembly), 2, 2,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_LOCAL_N2]))
        return FALSE;
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_local_n4",
                                 g_vertex_shader_lit_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_assembly), "fsub rf18, rf3, rf3 ; nop",
                                 g_lit_n_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_epilogue_assembly), 4, 2,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_LOCAL_N4]))
        return FALSE;
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_local_n8",
                                 g_vertex_shader_lit_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_assembly), "fsub rf18, rf3, rf3 ; nop",
                                 g_lit_n_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_epilogue_assembly), 8, 2,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_LOCAL_N8]))
        return FALSE;
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_textured_local_n2",
                                 g_vertex_shader_lit_textured_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_assembly), "fsub rf22, rf3, rf3 ; nop",
                                 g_lit_n_textured_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_textured_epilogue_assembly), 2, 2,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_LOCAL_N2]))
        return FALSE;
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_textured_local_n4",
                                 g_vertex_shader_lit_textured_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_assembly), "fsub rf22, rf3, rf3 ; nop",
                                 g_lit_n_textured_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_textured_epilogue_assembly), 4, 2,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_LOCAL_N4]))
        return FALSE;
    if (!v3d_assemble_multilight(&device->deviceInfo, "vertex_lit_textured_local_n8",
                                 g_vertex_shader_lit_textured_assembly, V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_assembly), "fsub rf22, rf3, rf3 ; nop",
                                 g_lit_n_textured_epilogue_assembly, V3D_ARRAY_SIZE(g_lit_n_textured_epilogue_assembly), 8, 2,
                                 &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_LOCAL_N8]))
        return FALSE;

    /* The real-w and two-unit multitexture shapes' spot and local-viewer twins
     * (VERTEX_LIT_REALW_SPOT_N2 .. _MULTITEXTURE_LOCAL_N8), in enum order. No
     * plain twins: the spot block lights a light that is not a spot exactly as
     * the plain block does, in as many instructions. */
    {
        static const char* const names[12] = {
            "vertex_lit_realw_spot_n2", "vertex_lit_realw_spot_n4", "vertex_lit_realw_spot_n8",
            "vertex_lit_realw_local_n2", "vertex_lit_realw_local_n4", "vertex_lit_realw_local_n8",
            "vertex_lit_multitexture_spot_n2", "vertex_lit_multitexture_spot_n4", "vertex_lit_multitexture_spot_n8",
            "vertex_lit_multitexture_local_n2", "vertex_lit_multitexture_local_n4", "vertex_lit_multitexture_local_n8"
        };
        int v;

        for (v = 0; v < 12; v++)
        {
            int mt = (v >= 6);

            if (!v3d_assemble_multilight_pre(&device->deviceInfo, names[v],
                                             mt ? g_vertex_shader_lit_multitexture_assembly : g_vertex_shader_lit_realw_assembly,
                                             mt ? (int)V3D_ARRAY_SIZE(g_vertex_shader_lit_multitexture_assembly)
                                                : (int)V3D_ARRAY_SIZE(g_vertex_shader_lit_realw_assembly),
                                             "fsub rf22, rf3, rf3 ; nop",
                                             mt ? NULL : g_lit_n_realw_pre_assembly,
                                             mt ? 0 : (int)V3D_ARRAY_SIZE(g_lit_n_realw_pre_assembly),
                                             mt ? g_lit_n_multitexture_epilogue_assembly : g_lit_n_textured_epilogue_assembly,
                                             mt ? (int)V3D_ARRAY_SIZE(g_lit_n_multitexture_epilogue_assembly)
                                                : (int)V3D_ARRAY_SIZE(g_lit_n_textured_epilogue_assembly),
                                             2 << (v % 3), ((v % 6) < 3) ? 1 : 2, NULL,
                                             &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_REALW_SPOT_N2 + v]))
                return FALSE;
        }
    }

    /* The colour-material twins (VERTEX_LIT_COLORMATERIAL_SPOT_N2 ..
     * _MULTITEXTURE_COLORMATERIAL_LOCAL_N8), in enum order: the untextured,
     * textured, real-w and two-unit shapes' spot then local-viewer shaders, the
     * colour read from the shape's rows. Spot blocks only, as for the table
     * above: they light a light that is not a spot as the plain ones do. */
    {
        static const char* const names[24] = {
            "vertex_lit_colormaterial_spot_n2", "vertex_lit_colormaterial_spot_n4", "vertex_lit_colormaterial_spot_n8",
            "vertex_lit_colormaterial_local_n2", "vertex_lit_colormaterial_local_n4", "vertex_lit_colormaterial_local_n8",
            "vertex_lit_textured_colormaterial_spot_n2", "vertex_lit_textured_colormaterial_spot_n4", "vertex_lit_textured_colormaterial_spot_n8",
            "vertex_lit_textured_colormaterial_local_n2", "vertex_lit_textured_colormaterial_local_n4", "vertex_lit_textured_colormaterial_local_n8",
            "vertex_lit_realw_colormaterial_spot_n2", "vertex_lit_realw_colormaterial_spot_n4", "vertex_lit_realw_colormaterial_spot_n8",
            "vertex_lit_realw_colormaterial_local_n2", "vertex_lit_realw_colormaterial_local_n4", "vertex_lit_realw_colormaterial_local_n8",
            "vertex_lit_multitexture_colormaterial_spot_n2", "vertex_lit_multitexture_colormaterial_spot_n4", "vertex_lit_multitexture_colormaterial_spot_n8",
            "vertex_lit_multitexture_colormaterial_local_n2", "vertex_lit_multitexture_colormaterial_local_n4", "vertex_lit_multitexture_colormaterial_local_n8"
        };
        static const char** const bases[4] = {
            g_vertex_shader_lit_assembly, g_vertex_shader_lit_textured_assembly,
            g_vertex_shader_lit_realw_assembly, g_vertex_shader_lit_multitexture_assembly
        };
        static const int nbases[4] = {
            (int)V3D_ARRAY_SIZE(g_vertex_shader_lit_assembly), (int)V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_assembly),
            (int)V3D_ARRAY_SIZE(g_vertex_shader_lit_realw_assembly), (int)V3D_ARRAY_SIZE(g_vertex_shader_lit_multitexture_assembly)
        };
        static const char** const cols[4] = {
            g_lit_n_cm_colour_c6, g_lit_n_cm_colour_c8, g_lit_n_cm_colour_c9, g_lit_n_cm_colour_c10
        };
        int v;

        for (v = 0; v < 24; v++)
        {
            int sh = v / 6;
            const char** epi = (sh == 0) ? g_lit_n_epilogue_assembly
                             : ((sh == 3) ? g_lit_n_multitexture_epilogue_assembly : g_lit_n_textured_epilogue_assembly);
            int nepi = (sh == 0) ? (int)V3D_ARRAY_SIZE(g_lit_n_epilogue_assembly)
                     : ((sh == 3) ? (int)V3D_ARRAY_SIZE(g_lit_n_multitexture_epilogue_assembly)
                                  : (int)V3D_ARRAY_SIZE(g_lit_n_textured_epilogue_assembly));

            if (!v3d_assemble_multilight_pre(&device->deviceInfo, names[v], bases[sh], nbases[sh],
                                             sh ? "fsub rf22, rf3, rf3 ; nop" : "fsub rf18, rf3, rf3 ; nop",
                                             (sh == 2) ? g_lit_n_realw_pre_assembly : NULL,
                                             (sh == 2) ? (int)V3D_ARRAY_SIZE(g_lit_n_realw_pre_assembly) : 0,
                                             epi, nepi, 2 << (v % 3), ((v % 6) < 3) ? 1 : 2, cols[sh],
                                             &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_LIT_COLORMATERIAL_SPOT_N2 + v]))
                return FALSE;
        }
    }

    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_smooth_skin",
                                  g_vertex_shader_smooth_skin_assembly,
                                  V3D_ARRAY_SIZE(g_vertex_shader_smooth_skin_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_SMOOTH_SKIN]))
        return FALSE;
    if (!v3d_assemble_one_shader(&device->deviceInfo, "vertex_smooth_textured_skin",
                                  g_vertex_shader_smooth_textured_skin_assembly,
                                  V3D_ARRAY_SIZE(g_vertex_shader_smooth_textured_skin_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_VERTEX_SMOOTH_TEXTURED_SKIN]))
        return FALSE;
    if (!v3d_assemble_one_shader(&device->deviceInfo, "coordinate_skin",
                                  g_coordinate_shader_skin_assembly,
                                  V3D_ARRAY_SIZE(g_coordinate_shader_skin_assembly),
                                  &v3d_shader_variants[V3D_SHADER_VARIANT_COORDINATE_SKIN]))
        return FALSE;

    return TRUE;
}


/*
 * ---------------------------------------------------------------------------
 * RUN-TIME GENERATED SHADERS (v3d_gen_program, v3d_shader_assembler.h)
 * ---------------------------------------------------------------------------
 *
 * The text of one program is written into an arena as a line list and goes
 * through v3d_assemble_into, as the built-in shaders and the multi-light
 * splice do. Every instruction shape below is one a hand-written shader in
 * this file already ships, except the logic op's xor and itof and the
 * stipple's ycd, xcd and tmua.
 *
 * FRAGMENT SHADER, in order:
 *  -1. the polygon stipple: the pixel's row loaded from memory, a discard
 *      where its bit is 0;
 *   0. a smooth point's centre distance, from the two implicit varyings;
 *   1. the lookups, every enabled unit's s,t from its two varyings and its two
 *      TMU config words (wrtmuc), in BATCHES: a 2D lookup writes two TMU
 *      registers and returns two words, and with four threads each thread
 *      has a quarter of the 16-entry TMU FIFOs, so a batch is at most two
 *      lookups (Mesa: ntq_tmu_fifo_overflow, 16 / threads). The multitexture
 *      shaders' two lookups are exactly one batch. A batch ends in a thread
 *      switch -- the doubled last-thrsw pair on the last batch, a single
 *      thrsw before -- and its results are read in issue order (ldtmu).
 *      A cube map's unit reads three varyings, s,t,r, and writes
 *      TMUT, TMUR and then TMUSCM, the cube map's trigger, with s; its three
 *      writes count against the thread's four in the input FIFO, so a cube
 *      lookup is a batch of its own (MESA lets the input FIFO overflow and
 *      stall; this stays inside it, as the 2D batches do);
 *   2. the primary colour: four varyings (smooth or lit) or four uniforms
 *      (flat), into rf12-rf15; the secondary colour into rf6-rf8; the clip
 *      distances, each discarding below 0;
 *   3. each enabled unit's combine, per channel, from the previous unit's
 *      result (the primary colour for the first) into the other of two
 *      register quads, rf16-19 and rf24-27; GL_TEXTURE_ENV_COLOR in rf20-23
 *      when an argument reads it. Every value lives in the register file:
 *      nothing in an accumulator crosses a thread switch, the last one being
 *      before any of this;
 *      then the colour sum with the secondary colour;
 *   4. GL_FOG: the textured fog shaders' block, its scratch on rf28-30;
 *      a smooth point's coverage, the disc shaders' block;
 *   5. the alpha test: the threshold, the compare and setmsf of the family's
 *      shaders, and the passthrough depth write (tlbu);
 *   6. the TLB write and the program-end thread switch.
 * Registers: rf0 W and rf2 Z (the payload, read by the varyings and the fog),
 * rf1 the fog's eye distance, rf3 a lookup's s, rf4-rf11 the four units'
 * texels (two f16 pairs each, r,g then b,a -- the textured shaders' order),
 * accumulators r0-r3 for one channel's arithmetic.
 *
 * VERTEX SHADER: unlit, the multitexture shader's matrix core after reading
 * position, every unit's s,t and the colour, all written out before the
 * core (every input is read before any output is written: the segments are
 * shared). Lit, VERTEX_LIT_TEXTURED or the twin the variant path would take
 * (real w, colour material, separate specular) -- or its multi-light splice
 * -- with its one s,t pair turned into one per unit, read into rf21-rf28 and
 * written out at once, the later inputs and outputs moved up to make room.
 * Skinned, the skinned shader whole; skinned and lit, a skinned prologue
 * that blends the position and the normal, then the lit shader after its
 * loads. Lighting, skinning, matrices and the uniform tail are the built-in
 * shaders'. The clip distances are stored at the start, past every input
 * word, or in the skinned shaders once the eye position is known.
 */
#include "../include/v3d_context.h"   /* V3D_ALPHAFUNC_* */

#define V3D_GEN_ARENA 24576

#ifdef MGLV3D_ASSEMBLE_REPORT
void (*v3d_gen_dump)(const char* stage, const char** lines, int n);
#endif

#define GEN_RF_S     3   /* a lookup's s */
#define GEN_RF_TEX   4   /* unit u's texel: rf(4 + 2u) r,g and rf(5 + 2u) b,a */
#define GEN_RF_PRIM 12   /* the primary colour, r g b a */
#define GEN_RF_P0   16   /* the two result quads */
#define GEN_RF_P1   24
#define GEN_RF_K    20   /* GL_TEXTURE_ENV_COLOR of the unit being combined */
#define GEN_RF_SEC   6   /* the secondary colour, r g b (SEPSPEC: unit 0 alone) */
#define GEN_RF_D    11   /* a smooth point's centre distance (POINT: unit 0 at most) */

/* Byte fields and three ints: the same layout under any packing (draw.c
 * checks the same sizes). */
typedef char v3d_gen_layout_check[(sizeof(V3DGenKey) == 92 && sizeof(V3DGenProgram) == 82) ? 1 : -1];

typedef struct
{
    const char**   lines;
    int            n;
    char*          arena;
    int            used;
    int            fail;
    int            far;        /* the vertex shader: VPM addresses past 15 through r3 */
    V3DGenProgram* prog;
} v3d_gen;

static int gen_vpm_index(const char* s, int* load, int* reg, const char** rest);
static const char* gen_fmt(v3d_gen* g, const char* fmt, ...);

/*
 * One line. In the vertex shader an ldvpmv_in or stvpmv address past 15
 * goes in r3 first: a small immediate stops at 15 (small_immediates[],
 * v3d_assembler.h, where "16".."31" are -16..-1), and MESA reads such an
 * address from a register (nir_to_vir.c). 2K as K + K, an odd one plus 1;
 * no vertex shader line the generator copies uses r3.
 */
static void gen_line(v3d_gen* g, const char* s)
{
    const char* rest;
    int load, reg = 0, n, k;

    if (g->far && (n = gen_vpm_index(s, &load, &reg, &rest)) >= 16)
    {
        g->far = 0;
        k = ((n & 1) || n > 30) ? (((n - 1) / 2 > 15) ? 15 : (n - 1) / 2) : n / 2;
        gen_line(g, gen_fmt(g, "add r3, %d, %d ; nop", k, k));
        if (n - 2 * k)
            gen_line(g, gen_fmt(g, "add r3, r3, %d ; nop", n - 2 * k));
        gen_line(g, load ? gen_fmt(g, "ldvpmv_in rf%d, r3%s", reg, rest) : gen_fmt(g, "stvpmv r3%s", rest));
        g->far = 1;
        return;
    }
    if (g->n >= V3D_SHADER_MAX_INSTRUCTIONS)
    {
        g->fail = 1;
        return;
    }
    g->lines[g->n++] = s;
}

/* A line from a format with %d (an int) and %s only: the library has no
 * sprintf. In the arena; a harmless nop and g->fail when it is full. */
static const char* gen_fmt(v3d_gen* g, const char* fmt, ...)
{
    va_list ap;
    char*   start = g->arena + g->used;
    char*   p = start;
    char*   end = g->arena + V3D_GEN_ARENA - 1;

    if (g->fail)
        return "nop ; nop";
    va_start(ap, fmt);
    for (; *fmt; fmt++)
    {
        if (fmt[0] == '%' && fmt[1] == 'd')
        {
            char digits[12];
            int  v = va_arg(ap, int), nd = 0;

            if (v < 0)
            {
                if (p < end) *p++ = '-';
                v = -v;
            }
            do { digits[nd++] = (char)('0' + v % 10); v /= 10; } while (v != 0 && nd < 11);
            while (nd > 0)
            {
                if (p < end) *p++ = digits[--nd];
                else nd--;
            }
            fmt++;
        }
        else if (fmt[0] == '%' && fmt[1] == 's')
        {
            const char* s = va_arg(ap, const char*);

            while (*s)
            {
                if (p < end) *p++ = *s;
                s++;
            }
            fmt++;
        }
        else if (p < end)
            *p++ = *fmt;
    }
    va_end(ap);
    if (p >= end)
    {
        g->fail = 1;
        return "nop ; nop";
    }
    *p++ = 0;
    g->used = (int)(p - g->arena);
    return start;
}

/* The next fragment uniform word is `what` (V3D_GEN_U_*). */
static void gen_uniform(v3d_gen* g, int what)
{
    if (g->prog->nfu >= V3D_GEN_MAX_UNIFORMS)
    {
        g->fail = 1;
        return;
    }
    g->prog->fu[g->prog->nfu++] = (v3d_u8)what;
}

static int gen_nargs(int func)
{
    switch (func)
    {
        case V3D_GEN_COMB_REPLACE:     return 1;
        case V3D_GEN_COMB_INTERPOLATE: return 3;
        default:                       return 2;
    }
}

/* A unit's coordinate varyings and vertex words: s,t for a 2D texture, s,t,r
 * for a cube map. Its lookup writes as many TMU registers. */
static int gen_ncomp(const V3DGenUnit* U)
{
    return (U->target != V3D_GEN_TARGET_2D) ? 3 : 2;   /* a cube map's or a 3D texture's r */
}

/* Every enabled unit's coordinate words, in unit order. */
static int gen_coord_words(const V3DGenKey* k)
{
    int u, n = 0;

    for (u = 0; u < V3D_GEN_UNITS; u++)
        if (k->unit[u].env != V3D_GEN_ENV_OFF)
            n += gen_ncomp(&k->unit[u]);
    return n;
}

/* Unit U's coordinate c as a skinned key generates it (V3D_GEN_TG_*). */
static int gen_tg(const V3DGenUnit* U, int c)
{
    static const v3d_u8 r[4] = { V3D_GEN_TG_NONE, V3D_GEN_TG_EYE, V3D_GEN_TG_REFL, V3D_GEN_TG_NORMAL };

    return (c < 2) ? (U->gen >> (3 * c)) & 7 : r[(U->gen >> 6) & 3];
}

/* A skinned key's generated coordinates: bit 0 any, bit 1 a mode that reads
 * the normal (sphere, reflection or normal map), bit 2 one that reads the
 * reflection vector, bit 3 a sphere map. */
static int gen_skin_tg(const V3DGenKey* k)
{
    int u, c, m, f = 0;

    for (u = 0; u < V3D_GEN_UNITS; u++)
        for (c = 0; k->unit[u].env != V3D_GEN_ENV_OFF && c < gen_ncomp(&k->unit[u]); c++)
        {
            m = gen_tg(&k->unit[u], c);
            f |= (m != V3D_GEN_TG_NONE) | ((m >= V3D_GEN_TG_SPHERE) << 1) |
                 ((m == V3D_GEN_TG_SPHERE || m == V3D_GEN_TG_REFL) << 2) | ((m == V3D_GEN_TG_SPHERE) << 3);
        }
    return f;
}

/* The vertex shader's input words: position (four with a real w), the
 * units' coordinates, then the colour, or lit the normal (and colour
 * material's colour), then skinned four weights and the index word -- the
 * normal there too, before the colour, when a generated coordinate reads it. */
static int gen_in_words(const V3DGenKey* k)
{
    int n2 = gen_coord_words(k);

    if (k->flags & V3D_GEN_F_SKIN)
        return (k->real_w ? 4 : 3) + n2 + ((k->lit || (gen_skin_tg(k) & 2)) ? 3 : 0)
               + (k->lit ? ((k->flags & V3D_GEN_F_COLMAT) ? 4 : 0) : 4) + 5;
    return (k->real_w ? 4 : 3) + n2
           + (k->lit ? 3 + ((k->flags & V3D_GEN_F_COLMAT) ? 4 : 0)
                     : ((k->colour == V3D_GEN_COLOUR_VARYING) ? 4 : 0));
}

/* The varyings before the clip distances: the coordinates, the colour, and
 * the secondary colour's three. */
static int gen_vary_colours(const V3DGenKey* k)
{
    return gen_coord_words(k) + ((k->lit || k->colour == V3D_GEN_COLOUR_VARYING) ? 4 : 0)
           + ((k->flags & V3D_GEN_F_SEPSPEC) ? 3 : 0);
}

/* Filler varyings before the distances, which the vertex shader stores at
 * its start: they keep those stores past every input word, as a
 * colour-material shader reads its colour after the lighting (the segments
 * are shared). The skinned shaders store them once every input but colour
 * material's colour is read, so they pass that colour alone. */
static int gen_clip_fill(const V3DGenKey* k)
{
    int f = gen_in_words(k) - (4 + gen_vary_colours(k));

    if (k->flags & V3D_GEN_F_SKIN)
        f = (k->lit && (k->flags & V3D_GEN_F_COLMAT)) ? 10 + (k->real_w ? 1 : 0) + gen_coord_words(k)
                                                        - (4 + gen_vary_colours(k)) : 0;
    return (k->clip && f > 0) ? f : 0;
}

/* A line "ldvpmv_in rfR, N ; ..." (*load 1, *reg R) or "stvpmv N, ..."
 * (*load 0): N, and in *rest what follows it. -1 for any other line. No C
 * library here, so by hand. */
static int gen_vpm_index(const char* s, int* load, int* reg, const char** rest)
{
    static const char ld[] = "ldvpmv_in", st[] = "stvpmv";
    int i, n = 0;

    for (i = 0; ld[i] && s[i] == ld[i]; i++)
        ;
    *load = (ld[i] == 0);
    if (!*load)
    {
        for (i = 0; st[i] && s[i] == st[i]; i++)
            ;
        if (st[i] != 0)
            return -1;
    }
    s += i;
    while (*s == ' ')
        s++;
    if (*load)
    {
        if (s[0] != 'r' || s[1] != 'f' || s[2] < '0' || s[2] > '9')
            return -1;
        for (*reg = 0, s += 2; *s >= '0' && *s <= '9'; s++)
            *reg = *reg * 10 + (*s - '0');
        while (*s == ' ')
            s++;
        if (*s++ != ',')
            return -1;
        while (*s == ' ')
            s++;
    }
    if (*s < '0' || *s > '9')
        return -1;
    for (; *s >= '0' && *s <= '9'; s++)
        n = n * 10 + (*s - '0');
    *rest = s;
    return n;
}

/*
 * Argument i of unit u's RGB (part 0) or alpha (part 1) function, for channel
 * ch: a register operand (a texel half with its unpack, a colour register),
 * or `acc` after an instruction that leaves it there -- ONE_MINUS operands,
 * and an ALPHA texture's colour, which GL 1.3 (table 3.21) makes 0 in a
 * combine while the texture holds 1.
 */
static const char* gen_arg(v3d_gen* g, const V3DGenKey* k, int u, int part, int i, int ch,
                           int prev, const char* acc)
{
    const V3DGenUnit* U = &k->unit[u];
    int src  = part ? U->src_alpha[i] : U->src_rgb[i];
    int op   = part ? U->op_alpha[i]  : U->op_rgb[i];
    int comp = (part || op == V3D_GEN_OP_ALPHA || op == V3D_GEN_OP_ONE_MINUS_ALPHA) ? 3 : ch;
    int inv  = (op == V3D_GEN_OP_ONE_MINUS_COLOR || op == V3D_GEN_OP_ONE_MINUS_ALPHA);
    const char* v;

    if (src == V3D_GEN_SRC_TEXTURE || src >= V3D_GEN_SRC_TEXTURE0)
    {
        int t = (src == V3D_GEN_SRC_TEXTURE) ? u : src - V3D_GEN_SRC_TEXTURE0;

        if (t >= V3D_GEN_UNITS || k->unit[t].env == V3D_GEN_ENV_OFF)
            t = u;
        if (comp < 3 && k->unit[t].alpha_base)
        {
            gen_line(g, gen_fmt(g, inv ? "or %s, 0x3f800000, 0x3f800000 ; nop" : "or %s, 0, 0 ; nop", acc));
            return acc;
        }
        v = gen_fmt(g, "rf%d.%s", GEN_RF_TEX + 2 * t + (comp >> 1), (comp & 1) ? "h" : "l");
    }
    else if (src == V3D_GEN_SRC_CONSTANT)
        v = gen_fmt(g, "rf%d", GEN_RF_K + comp);
    else if (src == V3D_GEN_SRC_PRIMARY)
        v = gen_fmt(g, "rf%d", GEN_RF_PRIM + comp);
    else
        v = gen_fmt(g, "rf%d", prev + comp);

    if (!inv)
        return v;
    gen_line(g, gen_fmt(g, "fsub %s, 0x3f800000, %s ; nop", acc, v));
    return acc;
}

/*
 * One function on one channel -- part 0 the RGB function on channel ch (0-2),
 * part 1 the alpha function -- written to rf(dst): scaled and clamped to
 * [0,1], which GL 1.3 does after every unit. REPLACE, MODULATE and
 * INTERPOLATE of [0,1] values stay in [0,1], so at scale 1 they write their
 * register directly.
 */
static void gen_combine(v3d_gen* g, const V3DGenKey* k, int u, int part, int ch, int prev, int dst)
{
    const V3DGenUnit* U = &k->unit[u];
    int func  = part ? U->comb_alpha  : U->comb_rgb;
    int scale = part ? U->scale_alpha : U->scale_rgb;
    int clamp = (scale != 1 || func == V3D_GEN_COMB_ADD || func == V3D_GEN_COMB_ADD_SIGNED ||
                 func == V3D_GEN_COMB_SUBTRACT);
    const char* out = clamp ? "r0" : gen_fmt(g, "rf%d", dst);
    const char *a0, *a1, *a2;

    a0 = gen_arg(g, k, u, part, 0, ch, prev, "r1");
    switch (func)
    {
        case V3D_GEN_COMB_REPLACE:
            gen_line(g, gen_fmt(g, "nop ; fmov %s, %s", out, a0));
            break;
        case V3D_GEN_COMB_MODULATE:
            a1 = gen_arg(g, k, u, part, 1, ch, prev, "r2");
            gen_line(g, gen_fmt(g, "nop ; fmul %s, %s, %s", out, a0, a1));
            break;
        case V3D_GEN_COMB_ADD:
            a1 = gen_arg(g, k, u, part, 1, ch, prev, "r2");
            gen_line(g, gen_fmt(g, "fadd %s, %s, %s ; nop", out, a0, a1));
            break;
        case V3D_GEN_COMB_ADD_SIGNED:
            a1 = gen_arg(g, k, u, part, 1, ch, prev, "r2");
            gen_line(g, gen_fmt(g, "fadd r0, %s, %s ; nop", a0, a1));
            gen_line(g, gen_fmt(g, "fsub %s, r0, 0x3f000000 ; nop", out));
            break;
        case V3D_GEN_COMB_SUBTRACT:
            a1 = gen_arg(g, k, u, part, 1, ch, prev, "r2");
            gen_line(g, gen_fmt(g, "fsub %s, %s, %s ; nop", out, a0, a1));
            break;
        case V3D_GEN_COMB_INTERPOLATE:
            /* a0 * a2 + a1 * (1 - a2) = a1 + a2 * (a0 - a1) */
            a1 = gen_arg(g, k, u, part, 1, ch, prev, "r2");
            a2 = gen_arg(g, k, u, part, 2, ch, prev, "r3");
            gen_line(g, gen_fmt(g, "fsub r0, %s, %s ; nop", a0, a1));
            gen_line(g, gen_fmt(g, "nop ; fmul r0, r0, %s", a2));
            gen_line(g, gen_fmt(g, "fadd %s, r0, %s ; nop", out, a1));
            break;
        default:
            g->fail = 1;
            return;
    }
    if (!clamp)
        return;
    if (scale == 2)
        gen_line(g, "nop ; fmul r0, r0, 0x40000000");
    else if (scale == 4)
        gen_line(g, "nop ; fmul r0, r0, 0x40800000");
    gen_line(g, "fmax r0, r0, 0 ; nop");
    gen_line(g, gen_fmt(g, "fmin rf%d, r0, 0x3f800000 ; nop", dst));
}

/* DOT3_RGB(A): 4 * sum((a0 - 0.5)(a1 - 0.5)) over r, g, b, into every
 * channel of the result (alpha too for DOT3_RGBA), scaled and clamped. */
static void gen_dot3(v3d_gen* g, const V3DGenKey* k, int u, int prev, int dst)
{
    const V3DGenUnit* U = &k->unit[u];
    int ch;

    for (ch = 0; ch < 3; ch++)
    {
        const char* a0 = gen_arg(g, k, u, 0, 0, ch, prev, "r1");
        const char* a1;

        gen_line(g, gen_fmt(g, "fsub r1, %s, 0x3f000000 ; nop", a0));
        a1 = gen_arg(g, k, u, 0, 1, ch, prev, "r2");
        gen_line(g, gen_fmt(g, "fsub r2, %s, 0x3f000000 ; nop", a1));
        if (ch == 0)
            gen_line(g, "nop ; fmul r0, r1, r2");
        else
        {
            gen_line(g, "nop ; fmul r3, r1, r2");
            gen_line(g, "fadd r0, r0, r3 ; nop");
        }
    }
    gen_line(g, "nop ; fmul r0, r0, 0x40800000");
    if (U->scale_rgb == 2)
        gen_line(g, "nop ; fmul r0, r0, 0x40000000");
    else if (U->scale_rgb == 4)
        gen_line(g, "nop ; fmul r0, r0, 0x40800000");
    gen_line(g, "fmax r0, r0, 0 ; nop");
    gen_line(g, "fmin r0, r0, 0x3f800000 ; nop");
    for (ch = 0; ch < ((U->comb_rgb == V3D_GEN_COMB_DOT3_RGBA) ? 4 : 3); ch++)
        gen_line(g, gen_fmt(g, "or rf%d, r0, r0 ; nop", dst + ch));
}

/* Unit u's combine: GL_TEXTURE_ENV_COLOR first when an argument reads it,
 * then the RGB function and the alpha function. */
static void gen_unit(v3d_gen* g, const V3DGenKey* k, int u, int prev, int dst)
{
    const V3DGenUnit* U = &k->unit[u];
    int dot3 = (U->comb_rgb == V3D_GEN_COMB_DOT3_RGB || U->comb_rgb == V3D_GEN_COMB_DOT3_RGBA);
    int needk = 0, i, c;

    for (i = 0; i < (dot3 ? 2 : gen_nargs(U->comb_rgb)); i++)
        if (U->src_rgb[i] == V3D_GEN_SRC_CONSTANT)
            needk = 1;
    if (U->comb_rgb != V3D_GEN_COMB_DOT3_RGBA)
        for (i = 0; i < gen_nargs(U->comb_alpha); i++)
            if (U->src_alpha[i] == V3D_GEN_SRC_CONSTANT)
                needk = 1;
    if (needk)
        for (c = 0; c < 4; c++)
        {
            gen_line(g, gen_fmt(g, "nop ; nop ; ldunifrf.rf%d", GEN_RF_K + c));
            gen_uniform(g, V3D_GEN_U_ENVCOLOUR + u * 4 + c);
        }

    if (dot3)
        gen_dot3(g, k, u, prev, dst);
    else
        for (c = 0; c < 3; c++)
            gen_combine(g, k, u, 0, c, prev, dst + c);
    if (U->comb_rgb != V3D_GEN_COMB_DOT3_RGBA)
        gen_combine(g, k, u, 1, 3, prev, dst + 3);
}

/* GL_FOG on the colour in rf(c)..rf(c+2): g_fragment_shader_textured_fog_
 * assembly's block, its scratch on rf28-rf30 (see that shader for the
 * eleven words and the formula). */
static void gen_fog(v3d_gen* g, int c)
{
    int ch;

    gen_line(g, "nop ; nop ; ldunif");                 gen_uniform(g, V3D_GEN_U_FOG + 0);
    gen_line(g, "nop ; fmul rf1, rf0, r5 ; ldunif");   gen_uniform(g, V3D_GEN_U_FOG + 1);
    gen_line(g, "nop ; fmul r0, rf2, r5 ; ldunif");    gen_uniform(g, V3D_GEN_U_FOG + 2);
    gen_line(g, "fadd rf1, rf1, r0 ; nop");
    gen_line(g, "fadd rf1, rf1, r5 ; nop");
    gen_line(g, "fsub r0, r0, r0 ; nop");
    gen_line(g, "fsub r0, r0, rf1 ; nop");
    gen_line(g, "fmax rf1, rf1, r0 ; nop");
    gen_line(g, "nop ; nop ; ldunifrf.rf28");          gen_uniform(g, V3D_GEN_U_FOG + 3);
    gen_line(g, "nop ; nop ; ldunifrf.rf29");          gen_uniform(g, V3D_GEN_U_FOG + 4);
    gen_line(g, "nop ; fmul rf29, rf29, rf1");
    gen_line(g, "fadd rf28, rf28, rf29 ; nop ; ldunifrf.rf29"); gen_uniform(g, V3D_GEN_U_FOG + 5);
    gen_line(g, "nop ; fmul rf29, rf29, rf1 ; ldunifrf.rf30");  gen_uniform(g, V3D_GEN_U_FOG + 6);
    gen_line(g, "nop ; fmul rf30, rf30, rf1");
    gen_line(g, "nop ; fmul rf30, rf30, rf1");
    gen_line(g, "fadd rf29, rf29, rf30 ; nop");
    gen_line(g, "or exp, rf29, rf29 ; nop");
    gen_line(g, "nop ; nop");
    gen_line(g, "nop ; nop ; ldunifrf.rf29");          gen_uniform(g, V3D_GEN_U_FOG + 7);
    gen_line(g, "nop ; fmul rf28, rf28, rf29");
    gen_line(g, "fsub rf30, 0x3f800000, rf29 ; nop");
    gen_line(g, "nop ; fmul rf30, rf30, r4");
    gen_line(g, "fadd rf28, rf28, rf30 ; nop");
    gen_line(g, "fmax rf28, rf28, 0 ; nop");
    gen_line(g, "or rf29, 0x3f800000, 0x3f800000 ; nop");
    gen_line(g, "fmin rf28, rf28, rf29 ; nop ; ldunifrf.rf29"); gen_uniform(g, V3D_GEN_U_FOG + 8);
    for (ch = 0; ch < 3; ch++)
    {
        gen_line(g, gen_fmt(g, "fsub rf%d, rf%d, rf29 ; nop", c + ch, c + ch));
        gen_line(g, gen_fmt(g, "nop ; fmul rf%d, rf%d, rf28", c + ch, c + ch));
        if (ch < 2)
        {
            gen_line(g, gen_fmt(g, "fadd rf%d, rf%d, rf29 ; nop ; ldunifrf.rf29", c + ch, c + ch));
            gen_uniform(g, V3D_GEN_U_FOG + 9 + ch);
        }
        else
            gen_line(g, gen_fmt(g, "fadd rf%d, rf%d, rf29 ; nop", c + ch, c + ch));
    }
}

/* GL 1.1 4.1.9's logic op, k->logicop (1 GL_CLEAR ... 16 GL_SET), on the final
 * colour rfc..rfc+3, per channel (MESA's v3d_nir_lower_logic_ops). After the
 * program's last thread switch the scoreboard is held (MESA's
 * vir_emit_tlb_color_read); two fillers give its three ticks before the tile
 * buffer read, two f16 pairs in `vfpack tlb`'s order. Source and destination
 * become round(sat(x) * 255), the op runs on those, and the low 8 bits come
 * back as r/256 + r/65536, r/255 to 1.5e-5. Scratch rf4-rf9, done with here. */
static void gen_logicop(v3d_gen* g, int op, int c)
{
    static const char* const ops[17][2] = {
        { 0, 0 },
        { "sub rf7, rf7, rf7 ; nop", 0 },                          /* CLEAR */
        { "and rf7, rf7, rf8 ; nop", 0 },                          /* AND */
        { "not rf9, rf8 ; nop", "and rf7, rf7, rf9 ; nop" },       /* AND_REVERSE */
        { 0, 0 },                                                  /* COPY */
        { "not rf7, rf7 ; nop", "and rf7, rf7, rf8 ; nop" },       /* AND_INVERTED */
        { "or rf7, rf8, rf8 ; nop", 0 },                           /* NOOP */
        { "xor rf7, rf7, rf8 ; nop", 0 },                          /* XOR */
        { "or rf7, rf7, rf8 ; nop", 0 },                           /* OR */
        { "or rf7, rf7, rf8 ; nop", "not rf7, rf7 ; nop" },        /* NOR */
        { "xor rf7, rf7, rf8 ; nop", "not rf7, rf7 ; nop" },       /* EQUIV */
        { "not rf7, rf8 ; nop", 0 },                               /* INVERT */
        { "not rf9, rf8 ; nop", "or rf7, rf7, rf9 ; nop" },        /* OR_REVERSE */
        { "not rf7, rf7 ; nop", 0 },                               /* COPY_INVERTED */
        { "not rf7, rf7 ; nop", "or rf7, rf7, rf8 ; nop" },        /* OR_INVERTED */
        { "and rf7, rf7, rf8 ; nop", "not rf7, rf7 ; nop" },       /* NAND */
        { "or rf7, rf6, rf6 ; nop", 0 }                            /* SET */
    };
    int dst = (op != 1 && op != 4 && op != 13 && op != 16), ch;

    if (op < 1 || op > 16)
    {
        g->fail = 1;
        return;
    }
    if (op == 4)
        return;
    gen_line(g, "nop ; nop");
    gen_line(g, "nop ; nop");
    if (dst)
    {
        gen_line(g, "nop ; nop ; ldtlb.rf4");
        gen_line(g, "nop ; nop ; ldtlb.rf5");
    }
    gen_line(g, "or rf6, 15, 15 ; nop");
    gen_line(g, "shl rf6, rf6, 4 ; nop");
    gen_line(g, "or rf6, rf6, 15 ; nop");
    for (ch = 0; ch < 4; ch++)
    {
        gen_line(g, gen_fmt(g, "fmax rf7, rf%d, 0 ; nop", c + ch));
        gen_line(g, "fmin rf7, rf7, 0x3f800000 ; nop");
        gen_line(g, "nop ; fmul rf9, rf7, 0x43000000");
        gen_line(g, "fadd rf9, rf9, rf9 ; nop");
        gen_line(g, "fsub rf9, rf9, rf7 ; nop");
        gen_line(g, "ftoin rf7, rf9 ; nop");
        if (dst)
        {
            gen_line(g, "sub rf8, rf8, rf8 ; nop");
            gen_line(g, gen_fmt(g, "fadd rf8, rf8, rf%d.%s ; nop", (ch < 2) ? 4 : 5, (ch & 1) ? "h" : "l"));
            gen_line(g, "nop ; fmul rf9, rf8, 0x43000000");
            gen_line(g, "fadd rf9, rf9, rf9 ; nop");
            gen_line(g, "fsub rf9, rf9, rf8 ; nop");
            gen_line(g, "ftoin rf8, rf9 ; nop");
        }
        gen_line(g, ops[op][0]);
        if (ops[op][1])
            gen_line(g, ops[op][1]);
        gen_line(g, "and rf7, rf7, rf6 ; nop");
        gen_line(g, "itof rf7, rf7 ; nop");
        gen_line(g, "nop ; fmul rf7, rf7, 0x3b800000");
        gen_line(g, "nop ; fmul rf9, rf7, 0x3b800000");
        gen_line(g, gen_fmt(g, "fadd rf%d, rf7, rf9 ; nop", c + ch));
    }
}

static void gen_fragment(v3d_gen* g, const V3DGenKey* k)
{
    int units[V3D_GEN_UNITS];
    int nu = 0, i, j, u, c, prev, dst, a;

    for (u = 0; u < V3D_GEN_UNITS; u++)
        if (k->unit[u].env != V3D_GEN_ENV_OFF)
            units[nu++] = u;
    if ((nu == 0 && !k->clip && !k->logicop && !(k->flags & (V3D_GEN_F_STIPPLE | V3D_GEN_F_SKIN))) ||
        ((k->flags & V3D_GEN_F_POINT) && (nu > 1 || k->fog || k->alpha_func ||
                                          (k->flags & V3D_GEN_F_STIPPLE))) ||
        ((k->flags & V3D_GEN_F_SEPSPEC) && (nu != 1 || units[0] != 0 || !k->lit || k->fog || k->alpha_func)))
    {
        g->fail = 1;
        return;
    }

    /* -1. The polygon stipple, first as in MESA's nir_lower_pstipple_fs: the
     * pixel's row, 32 bits at (y & 31) x 4 -- a TMUA load, the config ~0 a
     * per-pixel 32-bit read needs no uniform for (MESA's
     * ntq_emit_tmu_general), read after a thread switch as every lookup in
     * a threaded fragment shader is (MESA's ntq_flush_tmu) -- then x's bit
     * shifted into the sign (shifts take x & 31); clear, the fragment is
     * discarded. */
    if (k->flags & V3D_GEN_F_STIPPLE)
    {
        gen_line(g, "nop ; nop ; ldunifrf.rf4");
        gen_uniform(g, V3D_GEN_U_STIPPLE);
        gen_line(g, "ycd rf3 ; nop");
        gen_line(g, "shl rf3, rf3, -5 ; nop");
        gen_line(g, "shr rf3, rf3, -7 ; nop");
        gen_line(g, "add tmua, rf3, rf4 ; nop");
        gen_line(g, "xcd rf5 ; nop");
        gen_line(g, "nop ; nop ; thrsw");
        gen_line(g, "nop ; nop");
        gen_line(g, "nop ; nop");
        gen_line(g, "nop ; nop ; ldtmu.rf4");
        gen_line(g, "shl.pushn -, rf4, rf5 ; nop");
        gen_line(g, "setmsf.ifna -, 0 ; nop");
    }

    /* 0. A smooth point: the point coordinate, two implicit varyings read
     * before every other, and the distance from the centre (the disc
     * shaders' opening, v3d_assembler.c), into GEN_RF_D. */
    if (k->flags & V3D_GEN_F_POINT)
    {
        gen_line(g, "nop ; nop ; ldvary.r0");
        gen_line(g, "nop ; fmul r1, r0, rf0");
        gen_line(g, "fadd rf11, r1, r5 ; nop");
        gen_line(g, "nop ; nop ; ldvary.r0");
        gen_line(g, "nop ; fmul r1, r0, rf0");
        gen_line(g, "fadd rf12, r1, r5 ; nop");
        gen_line(g, "fsub rf11, rf11, 0x3f000000 ; nop");
        gen_line(g, "fsub rf12, rf12, 0x3f000000 ; nop");
        gen_line(g, "nop ; fmul rf11, rf11, rf11");
        gen_line(g, "nop ; fmul rf12, rf12, rf12");
        gen_line(g, "fadd rf11, rf11, rf12 ; nop");
        gen_line(g, "or rf12, 0x3b800000, 0x3b800000 ; nop");
        gen_line(g, "nop ; fmul rf12, rf12, 0x3b800000");
        gen_line(g, "fadd rf11, rf11, rf12 ; nop");
        gen_line(g, "or rsqrt, rf11, rf11 ; nop");
        gen_line(g, "nop ; nop");
        gen_line(g, "nop ; fmul rf11, rf11, r4");
    }

    /* 1. The lookups, two to a batch -- and at most four TMU writes a batch,
     * the thread's share of the input FIFO, which two cube lookups (three
     * writes each) would pass: those go one to a batch. */
    i = 0;
    while (i < nu)
    {
        int start = i, words = 0, writes = 0;

        while (i < nu && words + 2 <= 4 && writes + gen_ncomp(&k->unit[units[i]]) <= 4)
        {
            words += 2;
            writes += gen_ncomp(&k->unit[units[i]]);
            i++;
        }
        for (j = start; j < i; j++)
        {
            int cube, three;

            u = units[j];
            cube = (k->unit[u].target == V3D_GEN_TARGET_CUBE);
            three = (k->unit[u].target != V3D_GEN_TARGET_2D);
            gen_line(g, "nop ; nop ; ldvary.r0 ; wrtmuc");
            gen_uniform(g, V3D_GEN_U_TMU_P0 + u);
            gen_line(g, "nop ; fmul r1, r0, rf0 ; wrtmuc");
            gen_uniform(g, V3D_GEN_U_TMU_P1 + u);
            gen_line(g, "fadd rf3, r1, r5 ; nop ; ldvary.r0");
            gen_line(g, "nop ; fmul r1, r0, rf0");
            if (three)
            {
                /* A cube map or a 3D texture: t, then r (its third
                 * varying), then s to TMUSCM, the cube map's trigger, or
                 * TMUS, below (MESA's v3d_tex.c: TMUT, TMUR, then the
                 * retiring write). */
                gen_line(g, "fadd tmut, r1, r5 ; nop ; ldvary.r0");
                gen_line(g, "nop ; fmul r1, r0, rf0");
                gen_line(g, "fadd tmur, r1, r5 ; nop");
            }
            else
                gen_line(g, "fadd tmut, r1, r5 ; nop");
            gen_line(g, "nop ; nop");
            if (j == i - 1)
            {
                /* The batch's last lookup carries the thread switch: the
                 * last-thrsw pair on the last batch, one thrsw before. Its
                 * trigger is in the second delay slot either way. */
                gen_line(g, "nop ; nop ; thrsw");
                gen_line(g, (i == nu) ? "nop ; nop ; thrsw" : "nop ; nop");
            }
            gen_line(g, cube ? "or tmuscm, rf3, rf3 ; nop" : "or tmus, rf3, rf3 ; nop");
        }
        for (j = start; j < i; j++)
        {
            u = units[j];
            gen_line(g, gen_fmt(g, "nop ; nop ; ldtmu.rf%d", GEN_RF_TEX + 2 * u));
            gen_line(g, gen_fmt(g, "nop ; nop ; ldtmu.rf%d", GEN_RF_TEX + 2 * u + 1));
        }
    }

    /* 2. The primary colour. */
    if (k->lit || k->colour == V3D_GEN_COLOUR_VARYING)
        for (c = 0; c < 4; c++)
        {
            gen_line(g, "nop ; nop ; ldvary.r0");
            gen_line(g, "nop ; fmul r1, r0, rf0");
            gen_line(g, gen_fmt(g, "fadd rf%d, r1, r5 ; nop", GEN_RF_PRIM + c));
        }
    else
        for (c = 0; c < 4; c++)
        {
            gen_line(g, gen_fmt(g, "nop ; nop ; ldunifrf.rf%d", GEN_RF_PRIM + c));
            gen_uniform(g, V3D_GEN_U_COLOUR + c);
        }
    /* The secondary colour's three, then the fillers (gen_clip_fill), read
     * and dropped. */
    if (k->flags & V3D_GEN_F_SEPSPEC)
        for (c = 0; c < 3; c++)
        {
            gen_line(g, "nop ; nop ; ldvary.r0");
            gen_line(g, "nop ; fmul r1, r0, rf0");
            gen_line(g, gen_fmt(g, "fadd rf%d, r1, r5 ; nop", GEN_RF_SEC + c));
        }
    for (c = gen_clip_fill(k); c > 0; c--)
    {
        gen_line(g, "nop ; nop ; ldvary.r0");
        gen_line(g, "nop ; nop");
    }

    /* 2b. The clip distances, a varying a plane after the colour: a fragment
     * with one below 0 is discarded (MESA's flt -- FCMP's N flag, IFA -- and
     * its conditional SETMSF). With no unit no lookup carried the thread
     * switches: the untextured shaders' last-thrsw pair after the last
     * varying read, and the gap before the final thrsw. */
    for (c = 0; c < k->clip; c++)
    {
        gen_line(g, "nop ; nop ; ldvary.r0");
        gen_line(g, "nop ; fmul r1, r0, rf0");
        gen_line(g, "fadd r2, r1, r5 ; nop");
        gen_line(g, "fcmp.pushn -, r2, 0 ; nop");
        gen_line(g, "setmsf.ifa -, 0 ; nop");
    }
    if (nu == 0)
    {
        gen_line(g, "nop ; nop ; thrsw");
        gen_line(g, "nop ; nop ; thrsw");
        gen_line(g, "nop ; nop");
    }

    /* 3. The units, each from the one before (unit 0's previous is the
     * primary colour, GL 1.3 3.8.13). */
    prev = GEN_RF_PRIM;
    dst  = GEN_RF_P0;
    for (j = 0; j < nu; j++)
    {
        gen_unit(g, k, units[j], prev, dst);
        prev = dst;
        dst  = (dst == GEN_RF_P0) ? GEN_RF_P1 : GEN_RF_P0;
    }

    /* The colour sum: the secondary colour added after the texture, each
     * channel clamped to 1 (the separate-specular shader's). */
    if (k->flags & V3D_GEN_F_SEPSPEC)
        for (c = 0; c < 3; c++)
        {
            gen_line(g, gen_fmt(g, "fadd rf%d, rf%d, rf%d ; nop", prev + c, prev + c, GEN_RF_SEC + c));
            gen_line(g, gen_fmt(g, "fmin rf%d, rf%d, 0x3f800000 ; nop", prev + c, prev + c));
        }

    /* 4. Fog. */
    if (k->fog)
        gen_fog(g, prev);

    a = prev + 3;

    /* A smooth point's coverage (the disc shaders'): the pixels from the
     * fragment to the rim at this size, clamped to [0,1]; none, discarded;
     * else alpha scaled by it. */
    if (k->flags & V3D_GEN_F_POINT)
    {
        gen_line(g, "nop ; nop ; ldunifrf.rf28");
        gen_uniform(g, V3D_GEN_U_POINTSIZE);
        gen_line(g, "or rf29, 0x3f000000, 0x3f000000 ; nop");
        gen_line(g, gen_fmt(g, "fsub rf29, rf29, rf%d ; nop", GEN_RF_D));
        gen_line(g, "nop ; fmul rf29, rf29, rf28");
        gen_line(g, "sub rf28, rf28, rf28 ; nop");
        gen_line(g, "fmax rf29, rf29, rf28 ; nop");
        gen_line(g, "fmin rf29, rf29, 0x3f800000 ; nop");
        gen_line(g, "fcmp.pushc -, rf29, rf28 ; nop");
        gen_line(g, "setmsf.ifa -, 0 ; nop");
        gen_line(g, gen_fmt(g, "nop ; fmul rf%d, rf%d, rf29", a, a));
    }

    /* 5. The alpha test (the families' compare and discard, on the final
     * alpha), and the passthrough depth write that goes with every discard. */
    if (k->alpha_func)
    {
        gen_line(g, "nop ; nop ; ldunifrf.rf28");
        gen_uniform(g, V3D_GEN_U_ALPHAREF);
        switch (k->alpha_func - 1)
        {
            case V3D_ALPHAFUNC_NEVER:
                gen_line(g, "setmsf -, 0 ; nop");
                break;
            case V3D_ALPHAFUNC_LESS:
                gen_line(g, gen_fmt(g, "fcmp.pushc -, rf28, rf%d ; nop", a));
                gen_line(g, "setmsf.ifa -, 0 ; nop");
                break;
            case V3D_ALPHAFUNC_EQUAL:
                gen_line(g, gen_fmt(g, "fcmp.pushz -, rf28, rf%d ; nop", a));
                gen_line(g, "setmsf.ifna -, 0 ; nop");
                break;
            case V3D_ALPHAFUNC_LEQUAL:
                gen_line(g, gen_fmt(g, "fcmp.pushc -, rf%d, rf28 ; nop", a));
                gen_line(g, "setmsf.ifna -, 0 ; nop");
                break;
            case V3D_ALPHAFUNC_GREATER:
                gen_line(g, gen_fmt(g, "fcmp.pushc -, rf%d, rf28 ; nop", a));
                gen_line(g, "setmsf.ifa -, 0 ; nop");
                break;
            case V3D_ALPHAFUNC_NOTEQUAL:
                gen_line(g, gen_fmt(g, "fcmp.pushz -, rf28, rf%d ; nop", a));
                gen_line(g, "setmsf.ifa -, 0 ; nop");
                break;
            case V3D_ALPHAFUNC_GEQUAL:
                gen_line(g, gen_fmt(g, "fcmp.pushc -, rf28, rf%d ; nop", a));
                gen_line(g, "setmsf.ifna -, 0 ; nop");
                break;
            default:
                g->fail = 1;
                return;
        }
    }
    /* The logic op, on the colour the alpha test passed. */
    if (k->logicop)
        gen_logicop(g, k->logicop, prev);

    if (k->alpha_func || k->clip || (k->flags & (V3D_GEN_F_POINT | V3D_GEN_F_STIPPLE)))
    {
        gen_line(g, gen_fmt(g, "or tlbu, rf%d, rf%d ; nop", a, a));
        gen_uniform(g, V3D_GEN_U_TLBCFG);
        g->prog->zwrite = 1;
    }

    /* 6. Out. */
    gen_line(g, gen_fmt(g, "vfpack tlb, rf%d, rf%d ; nop ; thrsw", prev, prev + 1));
    gen_line(g, gen_fmt(g, "vfpack tlb, rf%d, rf%d ; nop", prev + 2, prev + 3));
    gen_line(g, "nop                   ; nop");
}

/* The first distance's output word: after the colours and the fillers. */
static int gen_clip_out(const V3DGenKey* k)
{
    return 4 + gen_vary_colours(k) + gen_clip_fill(k);
}

/* Each plane's four words, next in the uniform stream, dotted with the
 * position in rfx..rfw (MESA's nir_lower_clip_vs) and stored at output word
 * out0 + i; the sum stays in r1, read the next instruction. */
static void gen_clip_dots(v3d_gen* g, int n, int out0, int rx, int ry, int rz, int rw)
{
    int i;

    for (i = 0; i < n; i++)
    {
        gen_line(g, "nop ; nop ; ldunif");
        gen_line(g, gen_fmt(g, "nop ; fmul r1, rf%d, r5 ; ldunif", rx));
        gen_line(g, gen_fmt(g, "nop ; fmul r0, rf%d, r5", ry));
        gen_line(g, "fadd r1, r1, r0 ; nop ; ldunif");
        gen_line(g, gen_fmt(g, "nop ; fmul r0, rf%d, r5", rz));
        gen_line(g, "fadd r1, r1, r0 ; nop ; ldunif");
        gen_line(g, gen_fmt(g, "nop ; fmul r0, rf%d, r5", rw));
        gen_line(g, "fadd r1, r1, r0 ; nop");
        gen_line(g, gen_fmt(g, "stvpmv %d, r1 ; nop", out0 + i));
    }
}

/* The clip distances, first in the vertex shader: each plane's four words
 * lead the vertex uniform stream, ahead of the core's own, dotted with the
 * object position and stored at once, at words past every input word
 * (gen_clip_fill), so no unread input is overwritten. */
static void gen_vertex_clip(v3d_gen* g, const V3DGenKey* k)
{
    if (!k->clip)
        return;
    gen_line(g, k->real_w ? "ldvpmv_in rf3, 3 ; nop" : "or rf3, 0x3f800000, 0x3f800000 ; nop");
    gen_line(g, "ldvpmv_in rf0, 0 ; nop");
    gen_line(g, "ldvpmv_in rf1, 1 ; nop");
    gen_line(g, "ldvpmv_in rf2, 2 ; nop");
    gen_clip_dots(g, k->clip, gen_clip_out(k), 0, 1, 2, 3);
}

/* Unlit: position (and w), every unit's s,t and the colour read, written out,
 * then the multitexture vertex shader's matrix core. */
static void gen_vertex_unlit(v3d_gen* g, const V3DGenKey* k, int nunits)
{
    const char** mt = g_vertex_shader_multitexture_assembly;
    int nmt = (int)V3D_ARRAY_SIZE(g_vertex_shader_multitexture_assembly);
    /* n2: every unit's coordinate words (two, three for a cube map). The
     * colour waits in rf25-rf28 -- or, past eight coordinate words, which
     * then reach rf28, in rf4-rf7, which the core below writes only after
     * everything here has been stored. */
    int pos = k->real_w ? 4 : 3, n2 = gen_coord_words(k), colour = (k->colour == V3D_GEN_COLOUR_VARYING);
    int cr = (n2 <= 8) ? 25 : 4;
    int i, from, to;

    (void)nunits;

    for (from = 0; from < nmt && !v3d_same_line(mt[from], "nop ; nop ; ldunif"); from++)
        ;
    for (to = from; to < nmt && !v3d_same_line(mt[to], "stvpmv 3, r4 ; nop"); to++)
        ;
    if (to >= nmt)
    {
        g->fail = 1;
        return;
    }

    gen_vertex_clip(g, k);
    gen_line(g, k->real_w ? "ldvpmv_in rf3, 3 ; nop" : "or rf3, 0x3f800000, 0x3f800000 ; nop");
    gen_line(g, "nop ; nop ; ldunifrf.rf10");   /* scale_p */
    gen_line(g, "nop ; nop ; ldunifrf.rf16");   /* scale_p_y, the core's register for it */
    gen_line(g, "ldvpmv_in rf0, 0 ; nop");
    gen_line(g, "ldvpmv_in rf1, 1 ; nop");
    gen_line(g, "ldvpmv_in rf2, 2 ; nop");
    for (i = 0; i < n2; i++)
        gen_line(g, gen_fmt(g, "ldvpmv_in rf%d, %d ; nop", 17 + i, pos + i));
    if (colour)
        for (i = 0; i < 4; i++)
            gen_line(g, gen_fmt(g, "ldvpmv_in rf%d, %d ; nop", cr + i, pos + n2 + i));
    for (i = 0; i < n2; i++)
        gen_line(g, gen_fmt(g, "stvpmv %d, rf%d ; nop", 4 + i, 17 + i));
    if (colour)
        for (i = 0; i < 4; i++)
            gen_line(g, gen_fmt(g, "stvpmv %d, rf%d ; nop", 4 + n2 + i, cr + i));
    for (i = from; i <= to; i++)
        gen_line(g, mt[i]);
    gen_line(g, "vpmwt -              ; nop");
    gen_line(g, "nop                  ; nop ; thrsw");
    gen_line(g, "nop                  ; nop");
    gen_line(g, "nop                  ; nop");
}

/* One line of a lit base (VERTEX_LIT_TEXTURED or a twin: real w, colour
 * material, separate specular; or the multi-light epilogue) with one s,t
 * pair a unit. pos is the base's s input (4 after a real w). The pair's
 * reads become n2 reads into rf21.., written out after the normal's z (every
 * input up to the coordinates' outputs is read by then); every later input
 * and output moves up by n2 - 2. found[] counts the s and t reads, the
 * normal's z and the s and t stores, each to be met once, so a changed base
 * fails here rather than drawing wrong. n2 counts three words for a cube
 * map's unit; past eight, which would run past rf28, the words start at rf19
 * (rf18 holds scale_p_y; nothing between the reads and the stores writes
 * rf19-rf30). */
#define GEN_LIT_CR(n2) (((n2) <= 8) ? 21 : 19)

static void gen_lit_line(v3d_gen* g, const char* s, int n2, int pos, int* found)
{
    const char* rest;
    int load, reg = 0, i, n = gen_vpm_index(s, &load, &reg, &rest);

    if (n < 0 || (load && n < pos) || (!load && n < 4))
        gen_line(g, s);
    else if (load && n == pos)
    {
        for (i = 0; i < n2; i++)
            gen_line(g, gen_fmt(g, "ldvpmv_in rf%d, %d ; nop", GEN_LIT_CR(n2) + i, pos + i));
        found[0]++;
    }
    else if (load && n == pos + 1)
        found[1]++;
    else if (load)
    {
        gen_line(g, gen_fmt(g, "ldvpmv_in rf%d, %d%s", reg, n - 2 + n2, rest));
        if (n == pos + 4)
        {
            for (i = 0; i < n2; i++)
                gen_line(g, gen_fmt(g, "stvpmv %d, rf%d ; nop", 4 + i, GEN_LIT_CR(n2) + i));
            found[2]++;
        }
    }
    else if (n == 4 || n == 5)
        found[n - 1]++;
    else
        gen_line(g, gen_fmt(g, "stvpmv %d%s", n - 2 + n2, rest));
}

/* Lit: the one-light base whole -- VERTEX_LIT_TEXTURED, or its real-w,
 * colour-material or separate-specular twin, as the variant path picks --
 * or up to its lighting and then the multi-light tail, k->lit light blocks
 * (plain, spot or local-viewer; a real w takes the spot ones, after the
 * divide by w), colour material's K1 halves and the textured epilogue: the
 * splice v3d_assemble_multilight makes. VPM lines through gen_lit_line. */
static void gen_vertex_lit(v3d_gen* g, const V3DGenKey* k, int nunits)
{
    int cm = (k->flags & V3D_GEN_F_COLMAT) != 0, sep = (k->flags & V3D_GEN_F_SEPSPEC) != 0;
    int kind = k->local ? 2 : (((k->flags & V3D_GEN_F_SPOT) || k->real_w) ? 1 : 0);
    const char** base;
    const char** tail = (kind == 2) ? g_lit_n_local_tail_assembly
                                    : (kind ? g_lit_n_spot_tail_assembly : g_lit_n_tail_assembly);
    const char** block = (kind == 2) ? g_lit_n_local_light_assembly
                                     : (kind ? g_lit_n_spot_light_assembly : g_lit_n_light_assembly);
    int ntail = (kind == 2) ? (int)V3D_ARRAY_SIZE(g_lit_n_local_tail_assembly)
                            : (kind ? (int)V3D_ARRAY_SIZE(g_lit_n_spot_tail_assembly) : (int)V3D_ARRAY_SIZE(g_lit_n_tail_assembly));
    int nblock = (kind == 2) ? (int)V3D_ARRAY_SIZE(g_lit_n_local_light_assembly)
                             : (kind ? (int)V3D_ARRAY_SIZE(g_lit_n_spot_light_assembly) : (int)V3D_ARRAY_SIZE(g_lit_n_light_assembly));
    int n2 = gen_coord_words(k), pos = k->real_w ? 4 : 3, nbase, stop, i, l;
    int cm1 = cm && k->lit == 1;
    const char** col = k->real_w ? g_lit_n_cm_colour_c9 : g_lit_n_cm_colour_c8;
    int found[5] = { 0, 0, 0, 0, 0 };

    (void)nunits;

    if ((k->lit != 1 && k->lit != 2 && k->lit != 4 && k->lit != 8) || (k->local && k->lit == 1) ||
        (sep && k->lit != 1) || (sep && (cm || k->real_w)) || (k->flags & V3D_GEN_F_SKIN))
    {
        g->fail = 1;
        return;
    }
    if (k->real_w)
    {
        base  = cm1 ? g_vertex_shader_lit_realw_colormaterial_assembly : g_vertex_shader_lit_realw_assembly;
        nbase = cm1 ? (int)V3D_ARRAY_SIZE(g_vertex_shader_lit_realw_colormaterial_assembly)
                    : (int)V3D_ARRAY_SIZE(g_vertex_shader_lit_realw_assembly);
    }
    else if (cm1)
    {
        base  = g_vertex_shader_lit_textured_colormaterial_assembly;
        nbase = (int)V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_colormaterial_assembly);
    }
    else if (sep)
    {
        base  = g_vertex_shader_lit_textured_sepspec_assembly;
        nbase = (int)V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_sepspec_assembly);
    }
    else
    {
        base  = g_vertex_shader_lit_textured_assembly;
        nbase = (int)V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_assembly);
    }
    stop = nbase;
    if (k->lit > 1)
    {
        for (stop = 0; stop < nbase && !v3d_same_line(base[stop], "fsub rf22, rf3, rf3 ; nop"); stop++)
            ;
        if (stop >= nbase)
        {
            g->fail = 1;
            return;
        }
    }
    gen_vertex_clip(g, k);
    for (i = 0; i < stop; i++)
        gen_lit_line(g, base[i], n2, pos, found);
    if (k->lit > 1)
    {
        if (k->real_w)
            for (i = 0; i < (int)V3D_ARRAY_SIZE(g_lit_n_realw_pre_assembly); i++)
                gen_line(g, g_lit_n_realw_pre_assembly[i]);
        for (i = 0; i < ntail; i++)
            gen_line(g, tail[i]);
        for (l = 0; l < k->lit; l++)
        {
            for (i = 0; i < nblock; i++)
                gen_line(g, block[i]);
            for (i = 0; cm && i < 3; i++)
                gen_lit_line(g, col[i], n2, pos, found);
            for (i = 0; cm && i < (int)V3D_ARRAY_SIZE(g_lit_n_cm_light_assembly); i++)
                gen_line(g, g_lit_n_cm_light_assembly[i]);
        }
        for (i = 0; cm && i < 4; i++)
            gen_lit_line(g, col[i], n2, pos, found);
        for (i = 0; cm && i < (int)V3D_ARRAY_SIZE(g_lit_n_cm_end_assembly); i++)
            gen_line(g, g_lit_n_cm_end_assembly[i]);
        for (i = 0; i < (int)V3D_ARRAY_SIZE(g_lit_n_textured_epilogue_assembly); i++)
            gen_lit_line(g, g_lit_n_textured_epilogue_assembly[i], n2, pos, found);
    }
    for (i = 0; i < 5; i++)
        if (found[i] != 1)
            g->fail = 1;
}

/* One line of the skinned smooth-textured shader with n2 coordinate words
 * in place of its s,t (gen_coord_words). The s,t reads at its top go; the
 * n2 words are read into gen_skin_cr just before its first store -- every
 * input is still unwritten there and the skinning's registers are free --
 * and stored after the position. Later inputs and outputs move up by
 * n2 - 2. found[] counts the s and t reads, the first and fourth stores and
 * the s and t stores, each to be met once. */
static const int gen_skin_cr[12] = { 19, 20, 21, 22, 23, 24, 25, 26, 27, 4, 5, 6 };

static void gen_skin_line(v3d_gen* g, const char* s, int n2, int* found)
{
    const char* rest;
    int load, reg = 0, i, n = gen_vpm_index(s, &load, &reg, &rest);

    if (n < 0 || (load && n < 3) || (!load && (n == 1 || n == 2)))
        gen_line(g, s);
    else if (load && (n == 3 || n == 4))
        found[n - 3]++;
    else if (load)
        gen_line(g, gen_fmt(g, "ldvpmv_in rf%d, %d%s", reg, n - 2 + n2, rest));
    else if (n == 0)
    {
        for (i = 0; i < n2; i++)
            gen_line(g, gen_fmt(g, "ldvpmv_in rf%d, %d ; nop", gen_skin_cr[i], 3 + i));
        gen_line(g, s);
        found[2]++;
    }
    else if (n == 3)
    {
        gen_line(g, s);
        for (i = 0; i < n2; i++)
            gen_line(g, gen_fmt(g, "stvpmv %d, rf%d ; nop", 4 + i, gen_skin_cr[i]));
        found[3]++;
    }
    else if (n == 4 || n == 5)
        found[n]++;
    else
        gen_line(g, gen_fmt(g, "stvpmv %d%s", n - 2 + n2, rest));
}

/*
 * A skinned key's coordinates with gen, after the blend and before any
 * output is written: every unit's words read into gen_skin_tg_cr, each
 * generated one replaced as texcube.c's tex_ExtGenVertex does it -- EYE the
 * plane . (x,y,z,w), NORMAL the normal (rf14-rf16), REFL r = u - 2 n (n.u)
 * with u the eye position made unit, SPHERE r / m + 1/2 with
 * m = 2 sqrt(rx^2 + ry^2 + (rz + 1)^2) -- and the unit's texture matrix
 * applied; the planes and rows from the uniforms, in unit order. The caller
 * stores them. Eye position rf0-rf3; scratch u rf21-23, r rf24-26, 1/m rf27,
 * the rsqrt floor 2^-16 in rf31.
 */
static const int gen_skin_tg_cr[12] = { 4, 5, 6, 7, 8, 9, 11, 12, 13, 17, 19, 20 };

static void gen_skin_texgen(v3d_gen* g, const V3DGenKey* k)
{
    int f = gen_skin_tg(k), n2 = gen_coord_words(k), at = 0, u, c, i, nc, s, t;

    for (i = 0; i < n2; i++)
        gen_line(g, gen_fmt(g, "ldvpmv_in rf%d, %d ; nop", gen_skin_tg_cr[i], (k->real_w ? 4 : 3) + i));
    gen_line(g, "nop ; fmul rf31, 0x3b800000, 0x3b800000");
    if ((f & 2) && (k->tg & V3D_GEN_TG_NORMALIZE))
    {
        gen_line(g, "nop ; fmul r0, rf14, rf14");
        gen_line(g, "nop ; fmul r1, rf15, rf15");
        gen_line(g, "fadd r0, r0, r1 ; fmul r1, rf16, rf16");
        gen_line(g, "fadd r0, r0, r1 ; nop");
        gen_line(g, "fmax rsqrt, r0, rf31 ; nop");
        gen_line(g, "nop ; nop");
        gen_line(g, "nop ; fmul rf14, rf14, r4");
        gen_line(g, "nop ; fmul rf15, rf15, r4");
        gen_line(g, "nop ; fmul rf16, rf16, r4");
    }
    if (f & 4)
    {
        gen_line(g, "nop ; fmul r0, rf0, rf0");
        gen_line(g, "nop ; fmul r1, rf1, rf1");
        gen_line(g, "fadd r0, r0, r1 ; fmul r1, rf2, rf2");
        gen_line(g, "fadd r0, r0, r1 ; nop");
        gen_line(g, "fmax rsqrt, r0, rf31 ; nop");
        gen_line(g, "nop ; nop");
        gen_line(g, "nop ; fmul rf21, rf0, r4");
        gen_line(g, "nop ; fmul rf22, rf1, r4");
        gen_line(g, "nop ; fmul rf23, rf2, r4");
        gen_line(g, "nop ; fmul r0, rf14, rf21");
        gen_line(g, "nop ; fmul r1, rf15, rf22");
        gen_line(g, "fadd r0, r0, r1 ; fmul r1, rf16, rf23");
        gen_line(g, "fadd r0, r0, r1 ; nop");
        gen_line(g, "fadd r0, r0, r0 ; nop");
        gen_line(g, "nop ; fmul r1, rf14, r0");
        gen_line(g, "fsub rf24, rf21, r1 ; fmul r1, rf15, r0");
        gen_line(g, "fsub rf25, rf22, r1 ; fmul r1, rf16, r0");
        gen_line(g, "fsub rf26, rf23, r1 ; nop");
    }
    if (f & 8)
    {
        gen_line(g, "fadd r2, rf26, 0x3f800000 ; nop");
        gen_line(g, "nop ; fmul r0, rf24, rf24");
        gen_line(g, "nop ; fmul r1, rf25, rf25");
        gen_line(g, "fadd r0, r0, r1 ; fmul r1, r2, r2");
        gen_line(g, "fadd r0, r0, r1 ; nop");
        gen_line(g, "fmax rsqrt, r0, rf31 ; nop");
        gen_line(g, "nop ; nop");
        gen_line(g, "nop ; fmul rf27, r4, 0x3f000000");
    }
    for (u = 0; u < V3D_GEN_UNITS; u++)
    {
        const V3DGenUnit* U = &k->unit[u];

        if (U->env == V3D_GEN_ENV_OFF)
            continue;
        nc = gen_ncomp(U);
        if (U->gen)
        {
            for (c = 0; c < nc; c++)
            {
                int d = gen_skin_tg_cr[at + c];

                switch (gen_tg(U, c))
                {
                    case V3D_GEN_TG_EYE:
                        gen_line(g, "nop ; nop ; ldunif");
                        gen_line(g, "nop ; fmul r1, rf0, r5 ; ldunif");
                        gen_line(g, "nop ; fmul r0, rf1, r5");
                        gen_line(g, "fadd r1, r1, r0 ; nop ; ldunif");
                        gen_line(g, "nop ; fmul r0, rf2, r5");
                        gen_line(g, "fadd r1, r1, r0 ; nop ; ldunif");
                        gen_line(g, "nop ; fmul r0, rf3, r5");
                        gen_line(g, gen_fmt(g, "fadd rf%d, r1, r0 ; nop", d));
                        break;
                    case V3D_GEN_TG_NORMAL:
                        gen_line(g, gen_fmt(g, "or rf%d, rf%d, rf%d ; nop", d, 14 + c, 14 + c));
                        break;
                    case V3D_GEN_TG_REFL:
                        gen_line(g, gen_fmt(g, "or rf%d, rf%d, rf%d ; nop", d, 24 + c, 24 + c));
                        break;
                    case V3D_GEN_TG_SPHERE:
                        gen_line(g, gen_fmt(g, "nop ; fmul r0, rf%d, rf27", 24 + c));
                        gen_line(g, gen_fmt(g, "fadd rf%d, r0, 0x3f000000 ; nop", d));
                        break;
                }
            }
            /* The texture matrix: rows s, t (a b tx, c d ty) for two
             * coordinates; s, t, r of four, q 1, for three -- the results in
             * r2 and r3 until the rows are done. */
            s = gen_skin_tg_cr[at];
            t = gen_skin_tg_cr[at + 1];
            if (nc == 2)
            {
                gen_line(g, "nop ; nop ; ldunif");
                gen_line(g, gen_fmt(g, "nop ; fmul r1, rf%d, r5 ; ldunif", s));
                gen_line(g, gen_fmt(g, "nop ; fmul r0, rf%d, r5 ; ldunif", t));
                gen_line(g, "fadd r1, r1, r0 ; nop");
                gen_line(g, "fadd r2, r1, r5 ; nop ; ldunif");
                gen_line(g, gen_fmt(g, "nop ; fmul r1, rf%d, r5 ; ldunif", s));
                gen_line(g, gen_fmt(g, "nop ; fmul r0, rf%d, r5 ; ldunif", t));
                gen_line(g, "fadd r1, r1, r0 ; nop");
                gen_line(g, gen_fmt(g, "fadd rf%d, r1, r5 ; nop", t));
                gen_line(g, gen_fmt(g, "or rf%d, r2, r2 ; nop", s));
            }
            else
            {
                int rr = gen_skin_tg_cr[at + 2];

                for (i = 0; i < 3; i++)
                {
                    gen_line(g, "nop ; nop ; ldunif");
                    gen_line(g, gen_fmt(g, "nop ; fmul r1, rf%d, r5 ; ldunif", s));
                    gen_line(g, gen_fmt(g, "nop ; fmul r0, rf%d, r5 ; ldunif", t));
                    gen_line(g, gen_fmt(g, "fadd r1, r1, r0 ; fmul r0, rf%d, r5 ; ldunif", rr));
                    gen_line(g, "fadd r1, r1, r0 ; nop");
                    gen_line(g, (i == 2) ? gen_fmt(g, "fadd rf%d, r1, r5 ; nop", rr)
                                         : (i == 0) ? "fadd r2, r1, r5 ; nop" : "fadd r3, r1, r5 ; nop");
                }
                gen_line(g, gen_fmt(g, "or rf%d, r2, r2 ; nop", s));
                gen_line(g, gen_fmt(g, "or rf%d, r3, r3 ; nop", t));
            }
        }
        at += nc;
    }
}

/*
 * Skinned and lit, with generated coordinates or with a real w: a prologue
 * reads every input but the colour (lit, colour material's; unlit with
 * texgen, the vertex colour), blends the eye position into rf0-rf2 with
 * w = sum of the weights in rf3, as the skinned shaders do -- a real w read
 * into rf3 once the index mask there is spent, each row's fourth column
 * times it, and the sum times it -- and the normal -- lit, or a mode reading it --
 * into rf14-rf16 by each matrix's inverse-transpose rows: three words a row
 * (TMUA, no config), 3072 bytes past the matrix's own (drawext.c). The
 * coordinates go out at once through gen_skin_lit_cr, or with gen after
 * gen_skin_texgen. Lit, the lit base after its loads, through gen_lit_line,
 * its modelview and normal matrix the identity: the planes from the
 * homogeneous eye position after its position stores, and before the
 * lighting the real-w tiers' divide by w, which sets rf3 to 1.0. Unlit, the
 * smooth-textured skinned shader's projection and stores, the planes from
 * rf28-rf30 before its VPM write.
 */
static const int gen_skin_lit_cr[12] = { 4, 5, 6, 7, 8, 9, 11, 12, 13, 17, 28, 29 };

/* A lit base line after its loads, through gen_lit_line; with a real w
 * (rw) a later read -- colour material's colour -- one word further on. */
static void gen_skin_base_line(v3d_gen* g, const char* s, int n2, int rw, int* found)
{
    const char* rest;
    int load, reg = 0, n = gen_vpm_index(s, &load, &reg, &rest);

    if (rw && load && n >= 5 && n != 7)
        gen_line(g, gen_fmt(g, "ldvpmv_in rf%d, %d%s", reg, n - 1 + n2, rest));
    else
        gen_lit_line(g, s, n2, 3, found);
}

static void gen_vertex_skin_eye(v3d_gen* g, const V3DGenKey* k)
{
    static const char* const nacc[3] = { "rf11", "rf12", "rf17" };
    const char** skin = g_vertex_shader_smooth_skin_assembly;
    int nskin = (int)V3D_ARRAY_SIZE(g_vertex_shader_smooth_skin_assembly);
    const char** sk2 = g_vertex_shader_smooth_textured_skin_assembly;
    int nsk2 = (int)V3D_ARRAY_SIZE(g_vertex_shader_smooth_textured_skin_assembly);
    int lit = (k->lit != 0), tg = gen_skin_tg(k), nn = lit || (tg & 2);
    int cm = (k->flags & V3D_GEN_F_COLMAT) != 0, sep = (k->flags & V3D_GEN_F_SEPSPEC) != 0;
    int kind = k->local ? 2 : ((k->flags & V3D_GEN_F_SPOT) ? 1 : 0);
    const char** tail = (kind == 2) ? g_lit_n_local_tail_assembly
                                    : (kind ? g_lit_n_spot_tail_assembly : g_lit_n_tail_assembly);
    const char** block = (kind == 2) ? g_lit_n_local_light_assembly
                                     : (kind ? g_lit_n_spot_light_assembly : g_lit_n_light_assembly);
    int ntail = (kind == 2) ? (int)V3D_ARRAY_SIZE(g_lit_n_local_tail_assembly)
                            : (kind ? (int)V3D_ARRAY_SIZE(g_lit_n_spot_tail_assembly) : (int)V3D_ARRAY_SIZE(g_lit_n_tail_assembly));
    int nblock = (kind == 2) ? (int)V3D_ARRAY_SIZE(g_lit_n_local_light_assembly)
                             : (kind ? (int)V3D_ARRAY_SIZE(g_lit_n_spot_light_assembly) : (int)V3D_ARRAY_SIZE(g_lit_n_light_assembly));
    int cm1 = cm && k->lit == 1;
    const char** base = cm1 ? g_vertex_shader_lit_textured_colormaterial_assembly
                      : (sep ? g_vertex_shader_lit_textured_sepspec_assembly : g_vertex_shader_lit_textured_assembly);
    int nbase = cm1 ? (int)V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_colormaterial_assembly)
                   : (sep ? (int)V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_sepspec_assembly)
                          : (int)V3D_ARRAY_SIZE(g_vertex_shader_lit_textured_assembly));
    int n2 = gen_coord_words(k), rw = (k->real_w != 0), p = rw ? 4 : 3;
    int ci = p + n2 + (nn ? 3 : 0), wi = ci + (lit ? (cm ? 4 : 0) : 4);
    int found[5] = { 1, 1, 1, 0, 0 };
    int from, to, s3 = -1, lz = 0, end, tt = 0, vp = 0, i, u, r, l, load, reg;
    const char* rest;

    if (k->colour != V3D_GEN_COLOUR_VARYING || n2 > (int)V3D_ARRAY_SIZE(gen_skin_lit_cr) ||
        (lit && ((k->lit != 1 && k->lit != 2 && k->lit != 4 && k->lit != 8) || (k->local && k->lit == 1) ||
                 (sep && k->lit != 1) || (sep && cm) ||
                 nbase < 11 || !v3d_same_line(base[0], "or rf3, 0x3f800000, 0x3f800000 ; nop") ||
                 !v3d_same_line(base[1], "nop ; nop ; ldunifrf.rf10") ||
                 !v3d_same_line(base[2], "nop ; nop ; ldunifrf.rf18"))) ||
        (!lit && ((!tg && !rw) || k->local || (k->flags & (V3D_GEN_F_COLMAT | V3D_GEN_F_SEPSPEC | V3D_GEN_F_SPOT)))))
    {
        g->fail = 1;
        return;
    }
    /* Lit, the base's top, which the prologue replaces: w = 1, its two
     * uniforms, loads 0-7; then its last position store and the lighting's
     * first line. Unlit, the smooth-textured skinned shader's projection,
     * after its eye position, to its VPM write. The skinned shader's lines
     * from the palette address to its sums. */
    if (lit)
    {
        for (i = 3; i < 11; i++)
            if (gen_vpm_index(base[i], &load, &reg, &rest) != i - 3 || !load)
                g->fail = 1;
        for (lz = 11; lz < nbase && !v3d_same_line(base[lz], "fsub rf22, rf3, rf3 ; nop"); lz++)
            if (gen_vpm_index(base[lz], &load, &reg, &rest) == 3 && !load)
                s3 = lz;
        if (lz >= nbase || s3 < 0)
            g->fail = 1;
    }
    else
    {
        for (tt = 0; tt < nsk2 && !v3d_same_line(sk2[tt], "or rf2, rf30, rf30 ; nop"); tt++)
            ;
        for (vp = tt; vp < nsk2 && !(sk2[vp][0] == 'v' && sk2[vp][1] == 'p' && sk2[vp][2] == 'm' &&
                                     sk2[vp][3] == 'w' && sk2[vp][4] == 't'); vp++)
            ;
        if (vp >= nsk2)
            g->fail = 1;
        tt++;
    }
    for (from = 0; from < nskin && !v3d_same_line(skin[from], "nop ; nop ; ldunifrf.rf27"); from++)
        ;
    for (to = from; to < nskin && !v3d_same_line(skin[to], "sub rf30, rf30, rf30 ; nop"); to++)
        ;
    if (g->fail || to >= nskin)
    {
        g->fail = 1;
        return;
    }

    gen_line(g, "nop ; nop ; ldunifrf.rf10");
    gen_line(g, "nop ; nop ; ldunifrf.rf18");
    for (i = 0; i < 3; i++)
        gen_line(g, gen_fmt(g, "ldvpmv_in rf%d, %d ; nop", i, i));
    for (i = 0; !tg && i < n2; i++)
        gen_line(g, gen_fmt(g, "ldvpmv_in rf%d, %d ; nop", gen_skin_lit_cr[i], p + i));
    for (i = 0; nn && i < 3; i++)
        gen_line(g, gen_fmt(g, "ldvpmv_in rf%d, %d ; nop", 14 + i, p + n2 + i));
    for (i = 0; i < 5; i++)
        gen_line(g, gen_fmt(g, "ldvpmv_in rf%d, %d ; nop", 19 + i, wi + i));
    for (i = 0; !lit && !tg && i < 4; i++)
        gen_line(g, gen_fmt(g, "ldvpmv_in rf%d, %d ; nop", 14 + i, ci + i));
    for (i = 0; !tg && i < n2; i++)
        gen_line(g, gen_fmt(g, "stvpmv %d, rf%d ; nop", 4 + i, gen_skin_lit_cr[i]));
    for (i = from; i <= to; i++)
        gen_line(g, skin[i]);
    if (nn)
    {
        gen_line(g, "sub rf11, rf11, rf11 ; nop");
        gen_line(g, "sub rf12, rf12, rf12 ; nop");
        gen_line(g, "sub rf17, rf17, rf17 ; nop");
        gen_line(g, "or rf13, 3, 3 ; nop");
        gen_line(g, "shl rf13, rf13, 10 ; nop");
    }
    if (rw)
        gen_line(g, "ldvpmv_in rf3, 3 ; nop");

    /* Per matrix (address rf23 + u, weight rf19 + u): eye += w (row .
     * (x,y,z,1)), the skinned shader's rows; normal += w (row . n), rf31
     * stepping through the inverse-transpose rows. */
    for (u = 0; u < 4; u++)
    {
        if (nn)
            gen_line(g, gen_fmt(g, "add rf31, rf%d, rf13 ; nop", 23 + u));
        for (r = 0; r < 3; r++)
        {
            gen_line(g, (r == 0) ? gen_fmt(g, "or tmuau, rf%d, rf%d ; nop", 23 + u, 23 + u)
                                 : gen_fmt(g, "add tmuau, rf%d, rf%d ; nop", 23 + u, (r == 1) ? 9 : 8));
            gen_line(g, "nop ; nop ; ldtmu.rf4");
            gen_line(g, "nop ; nop ; ldtmu.rf5");
            gen_line(g, "nop ; nop ; ldtmu.rf6");
            gen_line(g, "nop ; nop ; ldtmu.rf7");
            gen_line(g, "nop ; fmul r0, rf4, rf0");
            gen_line(g, "nop ; fmul r1, rf5, rf1");
            gen_line(g, "fadd r0, r0, r1 ; fmul r1, rf6, rf2");
            gen_line(g, rw ? "fadd r0, r0, r1 ; fmul r1, rf7, rf3" : "fadd r0, r0, r1 ; nop");
            gen_line(g, rw ? "fadd r0, r0, r1 ; nop" : "fadd r0, r0, rf7 ; nop");
            gen_line(g, gen_fmt(g, "nop ; fmul r0, r0, rf%d", 19 + u));
            gen_line(g, gen_fmt(g, "fadd rf%d, rf%d, r0 ; nop", 28 + r, 28 + r));
        }
        for (r = 0; nn && r < 3; r++)
        {
            gen_line(g, "or tmua, rf31, rf31 ; nop");
            gen_line(g, "add tmua, rf31, 4 ; nop");
            gen_line(g, "add tmua, rf31, 8 ; nop");
            gen_line(g, "add rf31, rf31, rf9 ; nop");
            gen_line(g, "nop ; nop ; ldtmu.rf4");
            gen_line(g, "nop ; nop ; ldtmu.rf5");
            gen_line(g, "nop ; nop ; ldtmu.rf6");
            gen_line(g, "nop ; fmul r0, rf4, rf14");
            gen_line(g, "nop ; fmul r1, rf5, rf15");
            gen_line(g, "fadd r0, r0, r1 ; fmul r1, rf6, rf16");
            gen_line(g, "fadd r0, r0, r1 ; nop");
            gen_line(g, gen_fmt(g, "nop ; fmul r0, r0, rf%d", 19 + u));
            gen_line(g, gen_fmt(g, "fadd %s, %s, r0 ; nop", nacc[r], nacc[r]));
        }
    }
    gen_line(g, "fadd r0, rf19, rf20 ; nop");
    gen_line(g, "fadd r0, r0, rf21 ; nop");
    gen_line(g, rw ? "fadd r0, r0, rf22 ; nop" : "fadd rf3, r0, rf22 ; nop");
    if (rw)
        gen_line(g, "nop ; fmul rf3, r0, rf3");
    gen_line(g, "or rf0, rf28, rf28 ; nop");
    gen_line(g, "or rf1, rf29, rf29 ; nop");
    gen_line(g, "or rf2, rf30, rf30 ; nop");
    if (nn)
    {
        gen_line(g, "or rf14, rf11, rf11 ; nop");
        gen_line(g, "or rf15, rf12, rf12 ; nop");
        gen_line(g, "or rf16, rf17, rf17 ; nop");
    }

    /* The generated coordinates; unlit, the colour into rf14-rf17 before
     * they are stored (the stores may reach its words), then the projection
     * and the planes. */
    if (tg)
    {
        gen_skin_texgen(g, k);
        for (i = 0; !lit && i < 4; i++)
            gen_line(g, gen_fmt(g, "ldvpmv_in rf%d, %d ; nop", 14 + i, ci + i));
        for (i = 0; i < n2; i++)
            gen_line(g, gen_fmt(g, "stvpmv %d, rf%d ; nop", 4 + i, gen_skin_tg_cr[i]));
    }
    if (!lit)
    {
        for (i = tt; i < vp; i++)
            gen_lit_line(g, sk2[i], n2, 3, found);
        gen_clip_dots(g, k->clip, gen_clip_out(k), 28, 29, 30, 3);
        for (i = vp; i < nsk2; i++)
            gen_line(g, sk2[i]);
        for (i = 0; i < 5; i++)
            if (found[i] != 1)
                g->fail = 1;
        return;
    }

    end = (k->lit > 1) ? lz : nbase;
    for (i = 11; i < end; i++)
    {
        if (i == lz)
            for (l = 0; l < (int)V3D_ARRAY_SIZE(g_lit_n_realw_pre_assembly); l++)
                gen_line(g, g_lit_n_realw_pre_assembly[l]);
        gen_skin_base_line(g, base[i], n2, rw, found);
        if (i == s3)
            gen_clip_dots(g, k->clip, gen_clip_out(k), 0, 1, 2, 3);
    }
    if (k->lit > 1)
    {
        for (i = 0; i < (int)V3D_ARRAY_SIZE(g_lit_n_realw_pre_assembly); i++)
            gen_line(g, g_lit_n_realw_pre_assembly[i]);
        for (i = 0; i < ntail; i++)
            gen_line(g, tail[i]);
        for (l = 0; l < k->lit; l++)
        {
            for (i = 0; i < nblock; i++)
                gen_line(g, block[i]);
            for (i = 0; cm && i < 3; i++)
                gen_skin_base_line(g, g_lit_n_cm_colour_c8[i], n2, rw, found);
            for (i = 0; cm && i < (int)V3D_ARRAY_SIZE(g_lit_n_cm_light_assembly); i++)
                gen_line(g, g_lit_n_cm_light_assembly[i]);
        }
        for (i = 0; cm && i < 4; i++)
            gen_skin_base_line(g, g_lit_n_cm_colour_c8[i], n2, rw, found);
        for (i = 0; cm && i < (int)V3D_ARRAY_SIZE(g_lit_n_cm_end_assembly); i++)
            gen_line(g, g_lit_n_cm_end_assembly[i]);
        for (i = 0; i < (int)V3D_ARRAY_SIZE(g_lit_n_textured_epilogue_assembly); i++)
            gen_skin_base_line(g, g_lit_n_textured_epilogue_assembly[i], n2, rw, found);
    }
    for (i = 0; i < 5; i++)
        if (found[i] != 1)
            g->fail = 1;
}

/* Skinned (a buffer-object draw under GL_VERTEX_BLEND_ARB with a clip
 * plane, or a packed one with any units): the skinned smooth shader, or the
 * smooth-textured one through gen_skin_line, and before its VPM write each
 * plane's distance from the blended eye position -- rf28-rf30, with w = sum
 * of the weights in rf3 -- the planes in eye space after the shader's own
 * 47 words. Lit, with generated coordinates or a real w, gen_vertex_skin_eye. */
static void gen_vertex_skin(v3d_gen* g, const V3DGenKey* k, int nunits)
{
    const char** base = nunits ? g_vertex_shader_smooth_textured_skin_assembly : g_vertex_shader_smooth_skin_assembly;
    int nbase = nunits ? (int)V3D_ARRAY_SIZE(g_vertex_shader_smooth_textured_skin_assembly)
                       : (int)V3D_ARRAY_SIZE(g_vertex_shader_smooth_skin_assembly);
    int n2 = gen_coord_words(k), at, i;
    int found[6] = { 0, 0, 0, 0, 0, 0 };

    if (k->lit || gen_skin_tg(k) || k->real_w)
    {
        gen_vertex_skin_eye(g, k);
        return;
    }
    if (k->real_w || k->colour != V3D_GEN_COLOUR_VARYING ||
        n2 > (int)V3D_ARRAY_SIZE(gen_skin_cr))
    {
        g->fail = 1;
        return;
    }
    for (at = 0; at < nbase && !(base[at][0] == 'v' && base[at][1] == 'p' && base[at][2] == 'm' &&
                                 base[at][3] == 'w' && base[at][4] == 't'); at++)
        ;
    if (at >= nbase)
    {
        g->fail = 1;
        return;
    }
    for (i = 0; i < at; i++)
        if (nunits)
            gen_skin_line(g, base[i], n2, found);
        else
            gen_line(g, base[i]);
    gen_clip_dots(g, k->clip, gen_clip_out(k), 28, 29, 30, 3);
    for (i = at; i < nbase; i++)
        gen_line(g, base[i]);
    for (i = 0; nunits && i < 6; i++)
        if (found[i] != 1)
            g->fail = 1;
}

/* The skinned coordinate shader with a real w: the position four words,
 * every later read one word on, w read into rf3 once the index mask there
 * is spent, each row's fourth column times w and the weights' sum times w,
 * as gen_vertex_skin_eye blends. Each change met as often as the shader has
 * its place, or it fails. */
static void gen_coord_skin_w(v3d_gen* g)
{
    const char** t = g_coordinate_shader_skin_assembly;
    int n = (int)V3D_ARRAY_SIZE(g_coordinate_shader_skin_assembly), i, at, load, reg = 0;
    int in = 0, rows = 0, w = 0, sum = 0;
    const char* rest;

    for (i = 0; i < n; i++)
    {
        at = gen_vpm_index(t[i], &load, &reg, &rest);
        if (load && at >= 3)
        {
            gen_line(g, gen_fmt(g, "ldvpmv_in rf%d, %d%s", reg, at + 1, rest));
            in++;
        }
        else if (i + 1 < n && v3d_same_line(t[i], "fadd r0, r0, r1 ; nop") &&
                 v3d_same_line(t[i + 1], "fadd r0, r0, rf7 ; nop"))
        {
            gen_line(g, "fadd r0, r0, r1 ; fmul r1, rf7, rf3");
            gen_line(g, "fadd r0, r0, r1 ; nop");
            i++;
            rows++;
        }
        else if (v3d_same_line(t[i], "fadd rf3, r0, rf22 ; nop"))
        {
            gen_line(g, "fadd r0, r0, rf22 ; nop");
            gen_line(g, "nop ; fmul rf3, r0, rf3");
            sum++;
        }
        else
        {
            gen_line(g, t[i]);
            if (v3d_same_line(t[i], "sub rf30, rf30, rf30 ; nop"))
            {
                gen_line(g, "ldvpmv_in rf3, 3 ; nop");
                w++;
            }
        }
    }
    if (in != 5 || rows != 12 || w != 1 || sum != 1)
        g->fail = 1;
}

int v3d_gen_program(V3DDevice* device, const V3DGenKey* key, V3DGenProgram* out,
                    v3d_qpu_instruction* code, int capacity)
{
    struct ExecBase* const SysBase = device->sysbase;
    v3d_gen g;
    int own_scratch = 0, ok = FALSE, nu = 0, u, cap;

    memset(out, 0, sizeof(*out));
    for (u = 0; u < V3D_GEN_UNITS; u++)
    {
        if (key->unit[u].env != V3D_GEN_ENV_OFF)
            nu++;
        else if (key->unit[u].gen)
            return FALSE;
        if (key->unit[u].gen && !(key->flags & V3D_GEN_F_SKIN))
            return FALSE;
    }
    if (nu == 0 && !key->clip && !key->logicop && !(key->flags & (V3D_GEN_F_STIPPLE | V3D_GEN_F_SKIN)))
        return FALSE;

    memset(&g, 0, sizeof(g));
    g.prog  = out;
    g.lines = (const char**)AllocVec(V3D_SHADER_MAX_INSTRUCTIONS * sizeof(const char*), MEMF_ANY);
    g.arena = (char*)AllocVec(V3D_GEN_ARENA, MEMF_ANY);
    if (unpackedInstructions == NULL)
    {
        unpackedInstructions = (struct v3d_qpu_instr*)AllocVec(V3D_SHADER_MAX_INSTRUCTIONS * sizeof(struct v3d_qpu_instr), MEMF_ANY);
        own_scratch = 1;
    }
    if (g.lines == NULL || g.arena == NULL || unpackedInstructions == NULL)
    {
        D(("v3d_gen_program: no memory\n"));
        ok = -1;
        goto done;
    }

    gen_fragment(&g, key);
#ifdef MGLV3D_ASSEMBLE_REPORT
    if (v3d_gen_dump != NULL && !g.fail)
        v3d_gen_dump("fragment", g.lines, g.n);
#endif
    cap = (capacity < V3D_SHADER_MAX_INSTRUCTIONS) ? capacity : V3D_SHADER_MAX_INSTRUCTIONS;
    if (g.fail || !v3d_assemble_into(&device->deviceInfo, "generated fragment", g.lines, g.n,
                                     code, cap, &out->frag_count))
    {
        D(("v3d_gen_program: the fragment shader failed (%ld lines)\n", (LONG)g.n));
        goto done;
    }

    g.n = 0;
    g.used = 0;
    g.far = 1;
    if (key->flags & V3D_GEN_F_SKIN)
        gen_vertex_skin(&g, key, nu);
    else if (key->lit)
        gen_vertex_lit(&g, key, nu);
    else
        gen_vertex_unlit(&g, key, nu);
#ifdef MGLV3D_ASSEMBLE_REPORT
    if (v3d_gen_dump != NULL && !g.fail)
        v3d_gen_dump("vertex", g.lines, g.n);
#endif
    cap = capacity - out->frag_count;
    if (cap > V3D_SHADER_MAX_INSTRUCTIONS)
        cap = V3D_SHADER_MAX_INSTRUCTIONS;
    if (g.fail || !v3d_assemble_into(&device->deviceInfo, "generated vertex", g.lines, g.n,
                                     code + out->frag_count, cap, &out->vert_count))
    {
        D(("v3d_gen_program: the vertex shader failed (%ld lines)\n", (LONG)g.n));
        goto done;
    }

    /* The coordinate shader: the built-in one for this position record,
     * assembled with the program so the program is all in one place; a
     * skinned one with a real w, gen_coord_skin_w's. */
    cap = capacity - out->frag_count - out->vert_count;
    if (cap > V3D_SHADER_MAX_INSTRUCTIONS)
        cap = V3D_SHADER_MAX_INSTRUCTIONS;
    if ((key->flags & V3D_GEN_F_SKIN) && key->real_w)
    {
        g.n = 0;
        g.used = 0;
        g.far = 0;
        gen_coord_skin_w(&g);
    }
    if (!((key->flags & V3D_GEN_F_SKIN) && key->real_w
          ? !g.fail && v3d_assemble_into(&device->deviceInfo, "generated coordinate", g.lines, g.n,
                                         code + out->frag_count + out->vert_count, cap, &out->coord_count)
          : (key->flags & V3D_GEN_F_SKIN)
          ? v3d_assemble_into(&device->deviceInfo, "generated coordinate", g_coordinate_shader_skin_assembly,
                              V3D_ARRAY_SIZE(g_coordinate_shader_skin_assembly),
                              code + out->frag_count + out->vert_count, cap, &out->coord_count)
          : key->real_w
          ? v3d_assemble_into(&device->deviceInfo, "generated coordinate", g_coordinate_shader_clipspace_assembly,
                              V3D_ARRAY_SIZE(g_coordinate_shader_clipspace_assembly),
                              code + out->frag_count + out->vert_count, cap, &out->coord_count)
          : v3d_assemble_into(&device->deviceInfo, "generated coordinate", g_coordinate_shader_assembly,
                              V3D_ARRAY_SIZE(g_coordinate_shader_assembly),
                              code + out->frag_count + out->vert_count, cap, &out->coord_count)))
    {
        D(("v3d_gen_program: the coordinate shader failed\n"));
        goto done;
    }

    /* Two coordinate words a 2D unit, three a cube map's (gen_coord_words),
     * the colour's four and the secondary colour's three, the fillers, then
     * a clip distance a plane. */
    out->nvary       = (v3d_u8)(gen_vary_colours(key) + gen_clip_fill(key) + key->clip);
    out->colour_vary = (v3d_u8)((key->lit || key->colour == V3D_GEN_COLOUR_VARYING) ? gen_coord_words(key) : 0xFF);
    out->in_words    = (v3d_u8)gen_in_words(key);
    out->out_words   = (v3d_u8)(4 + out->nvary);
    ok = TRUE;

done:
    if (own_scratch && unpackedInstructions != NULL)
    {
        FreeVec(unpackedInstructions);
        unpackedInstructions = NULL;
    }
    if (g.arena != NULL)
        FreeVec(g.arena);
    if (g.lines != NULL)
        FreeVec((APTR)g.lines);
    return ok;
}

/* One function of a combiner: f(a0 op0, a1 op1, a2 op2). */
static void gen_set(V3DGenUnit* u, int part, int func, int s0, int o0, int s1, int o1, int s2, int o2)
{
    if (part == 0)
    {
        u->comb_rgb = (v3d_u8)func;
        u->src_rgb[0] = (v3d_u8)s0; u->op_rgb[0] = (v3d_u8)o0;
        u->src_rgb[1] = (v3d_u8)s1; u->op_rgb[1] = (v3d_u8)o1;
        u->src_rgb[2] = (v3d_u8)s2; u->op_rgb[2] = (v3d_u8)o2;
    }
    else
    {
        u->comb_alpha = (v3d_u8)func;
        u->src_alpha[0] = (v3d_u8)s0; u->op_alpha[0] = (v3d_u8)o0;
        u->src_alpha[1] = (v3d_u8)s1; u->op_alpha[1] = (v3d_u8)o1;
        u->src_alpha[2] = (v3d_u8)s2; u->op_alpha[2] = (v3d_u8)o2;
    }
}

void v3d_gen_classic(V3DGenUnit* u, int mode, int base)
{
    /* Which of the texture's halves the table reads; the other is the
     * fragment's (PREVIOUS). */
    int has_rgb   = (base != V3D_TEXBASE_ALPHA);
    int has_alpha = (base != V3D_TEXBASE_NOALPHA && base != V3D_TEXBASE_LUMINANCE);
    /* The assembler's header defines single letters (A, B, D ...), so the
     * sources and operands go by longer names here. */
    const int sT = V3D_GEN_SRC_TEXTURE, sP = V3D_GEN_SRC_PREVIOUS, sK = V3D_GEN_SRC_CONSTANT;
    const int oC = V3D_GEN_OP_COLOR, oA = V3D_GEN_OP_ALPHA;

    memset(u, 0, sizeof(*u));
    u->env = V3D_GEN_ENV_COMBINE;
    u->target = V3D_GEN_TARGET_2D;
    u->alpha_base = (v3d_u8)(base == V3D_TEXBASE_ALPHA);
    u->scale_rgb = 1;
    u->scale_alpha = 1;

    switch (mode)
    {
        case V3D_GEN_CLASSIC_REPLACE:
            /* C = Ct (Cf for ALPHA); A = At (Af without alpha) */
            gen_set(u, 0, V3D_GEN_COMB_REPLACE, has_rgb ? sT : sP, oC, 0, 0, 0, 0);
            gen_set(u, 1, V3D_GEN_COMB_REPLACE, has_alpha ? sT : sP, oA, 0, 0, 0, 0);
            break;
        case V3D_GEN_CLASSIC_DECAL:
            /* C = Cf (1 - At) + Ct At; A = Af */
            gen_set(u, 0, V3D_GEN_COMB_INTERPOLATE, sT, oC, sP, oC, sT, oA);
            gen_set(u, 1, V3D_GEN_COMB_REPLACE, sP, oA, 0, 0, 0, 0);
            break;
        case V3D_GEN_CLASSIC_BLEND:
            /* C = Cf (1 - Ct) + Cc Ct; A = Af At (INTENSITY: Af (1 - It) + Ac It) */
            if (has_rgb)
                gen_set(u, 0, V3D_GEN_COMB_INTERPOLATE, sK, oC, sP, oC, sT, oC);
            else
                gen_set(u, 0, V3D_GEN_COMB_REPLACE, sP, oC, 0, 0, 0, 0);
            if (base == V3D_TEXBASE_INTENSITY)
                gen_set(u, 1, V3D_GEN_COMB_INTERPOLATE, sK, oA, sP, oA, sT, oA);
            else if (has_alpha)
                gen_set(u, 1, V3D_GEN_COMB_MODULATE, sT, oA, sP, oA, 0, 0);
            else
                gen_set(u, 1, V3D_GEN_COMB_REPLACE, sP, oA, 0, 0, 0, 0);
            break;
        case V3D_GEN_CLASSIC_ADD:
            /* C = Cf + Ct; A = Af At (INTENSITY: Af + It) */
            if (has_rgb)
                gen_set(u, 0, V3D_GEN_COMB_ADD, sT, oC, sP, oC, 0, 0);
            else
                gen_set(u, 0, V3D_GEN_COMB_REPLACE, sP, oC, 0, 0, 0, 0);
            if (base == V3D_TEXBASE_INTENSITY)
                gen_set(u, 1, V3D_GEN_COMB_ADD, sT, oA, sP, oA, 0, 0);
            else if (has_alpha)
                gen_set(u, 1, V3D_GEN_COMB_MODULATE, sT, oA, sP, oA, 0, 0);
            else
                gen_set(u, 1, V3D_GEN_COMB_REPLACE, sP, oA, 0, 0, 0, 0);
            break;
        default:
            /* GL_MODULATE: C = Cf Ct (Cf for ALPHA); A = Af At (Af without alpha) */
            if (has_rgb)
                gen_set(u, 0, V3D_GEN_COMB_MODULATE, sT, oC, sP, oC, 0, 0);
            else
                gen_set(u, 0, V3D_GEN_COMB_REPLACE, sP, oC, 0, 0, 0, 0);
            if (has_alpha)
                gen_set(u, 1, V3D_GEN_COMB_MODULATE, sT, oA, sP, oA, 0, 0);
            else
                gen_set(u, 1, V3D_GEN_COMB_REPLACE, sP, oA, 0, 0, 0, 0);
            break;
    }
}
