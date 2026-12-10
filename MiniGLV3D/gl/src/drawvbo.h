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
	int    rejected;
} d_vbo_draw;

#endif
