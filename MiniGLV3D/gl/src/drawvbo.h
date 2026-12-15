/*
 * drawvbo.h -- the buffer-object draw draw.c builds (d_DirectArrays) and
 * reads, and drawext.c draws skinned when a clip plane is enabled.
 */
#ifndef MGLV3D_DRAWVBO_H
#define MGLV3D_DRAWVBO_H

/*
 * A DIRECT DRAW from buffer objects (d_DrawArraysVBO).
 * While s_vbo is set, gl_EmitPrimitiveV3DEx reads no gathered vertex: the
 * attribute records point at the buffers' GPU copies (buffer.c,
 * vbo_GpuSlot) with the program's own strides, and the claims and pack
 * loops for positions, normals and texcoords are skipped. The address of
 * vertex 0 is already the draw's first vertex. A shape the direct path does
 * not cover sets `rejected` and returns before anything is emitted; the
 * caller then draws through the gathers.
 */
typedef struct
{
	FLOAT *pos, *norm, *tex;
	ULONG  pos_stride, norm_stride, tex_stride;
	/* An unlit smooth draw: the direct path's records (D_SR_DIRECT), the
	 * colour four bytes a vertex from the buffer's unswapped copy, or the
	 * current colour at stride 0 when col is NULL. */
	int    colour;
	UBYTE *col;
	ULONG  col_stride;
	/* A lit GL_COLOR_MATERIAL draw: col (never NULL here) is the tracked
	 * colour, the record a byte one (D_SR_VBOCOL). */
	int    cm;
	/* A skinned draw (D_SR_SKIN): the weights, from the buffer's swapped copy,
	 * and the palette indices, from its unswapped one (NULL under vertex
	 * blending alone: d_SkinUniforms' constant 0,1,2,3), with their component
	 * counts. */
	int    skin;
	FLOAT *wgt;
	ULONG  wgt_stride;
	UBYTE *mix;
	ULONG  mix_stride;
	int    wsize, isize;
	ULONG  max_index;               /* the highest vertex every record can read */
	ULONG  nidx;                    /* indexed: the index count, else 0 */
	ULONG  idx_base, idx_size, idx_offset;
	UBYTE  idx_type;                /* v3d_INDEX_TYPE_* */
	/* A packed blended draw for the generated program (draw.c d_SkinDraw,
	 * drawext.c mglv3d_ExtEmitSkin): every sampling unit's coordinates in
	 * unit order, two words a 2D unit and three a cube map's, ext_stride
	 * bytes a vertex. Lit, the normal (ext_nrm, NULL unlit) and, ext_cm,
	 * colour material's colour after it, ext_nrm_stride bytes a vertex.
	 * realw: pos holds x,y,z,w. */
	int    ext;
	FLOAT *ext_tex;
	ULONG  ext_stride;
	FLOAT *ext_nrm;
	ULONG  ext_nrm_stride;
	int    ext_cm;
	int    realw;
	/* A draw from buffers or a display list's GPU copy with texgen: drawn by
	 * the generated program alone (d_DirectEmit), which makes unit 0's s and
	 * t on the GPU; ext_nrm the normals when there are any. unblend: not a
	 * blended draw, the modelview the program's matrix at weight 1. */
	int    tg;
	int    unblend;
	int    rejected;
} d_vbo_draw;

/* The units a packed blended draw samples (drawext.c, mglv3d_ExtSkinUnits):
 * each one's cube map and texture matrix, applied as d_SkinDraw packs, and
 * whether units 2-3 and r come from an immediate block's side arrays. Its
 * texgen: the object-linear coordinates d_SkinDraw makes (obj, a bit each),
 * the eye-space ones the GPU makes (gpu, V3DGenUnit.gen; its texture matrix
 * then applies there), and nn when one of those reads the normal. */
#define D_SKIN_UNITS 4
typedef struct
{
	int   on[D_SKIN_UNITS], cube[D_SKIN_UNITS], tmon[D_SKIN_UNITS];
	int   obj[D_SKIN_UNITS], gpu[D_SKIN_UNITS];
	float tm[D_SKIN_UNITS][12];
	int   tcw, imm23, immr, nn;
} d_skin_units;

#endif
