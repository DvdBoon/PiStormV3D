/*
 * (C) 2026 Dennis van der Boon
 *
 * This file is part of the MiniGLV3D library project
 * See the file Licence.txt for more details
 */

/*
 * Vertex blending and matrix palettes: GL_ARB_vertex_blend and
 * GL_ARB_matrix_palette, the state half. Four vertex units, 64 palette
 * matrices.
 *
 * A blended vertex is sum(w_i x M_i x v) in eye space. Under
 * GL_MATRIX_PALETTE_ARB, M_i is palette matrix index_i; under
 * GL_VERTEX_BLEND_ARB alone it is GL_MODELVIEWi_ARB. The draw path (draw.c)
 * copies the matrices it needs into GPU memory and the skinned vertex shaders
 * read them per vertex; this file holds the state, the matrices and the entry
 * points.
 *
 * The palette and GL_MODELVIEW1-3_ARB are matrix pairs like ModelView[], so
 * every matrix call reaches them through context.h's CMATRIX, OMATRIX and
 * SMATRIX (p_Matrix, p_Switch). Their stacks are one deep.
 */

#include "sysinc.h"
#include <string.h>

extern void d_SkinLog(GLcontext context, int after);   /* draw.c */
extern int       g_mglv3d_dl_record;                                      /* dlist.c */
extern GLboolean dl_RecordSkin(GLcontext context, int index, GLint size,  /* dlist.c */
                               const GLfloat *w, const GLuint *m);

static void p_Identity(Matrix *m)
{
	int i;

	for (i = 0; i < 16; i++)
		m->v[i] = (i % 5 == 0) ? 1.0f : 0.0f;
	m->flags = MGLMAT_IDENTITY;
	m->Inverse = NULL;
}

/* Called by GLMatrixInit. */
void p_Init(GLcontext context)
{
	int i, k;

	context->VertexBlend_State = GL_FALSE;
	context->MatrixPalette_State = GL_FALSE;
	context->WeightSumUnity_State = GL_FALSE;
	context->WeightArray_State = GL_FALSE;
	context->MatrixIndexArray_State = GL_FALSE;
	context->PaletteDirty = GL_TRUE;
	context->ActiveVertexUnits = 1;
	context->CurrentPaletteMatrix = 0;
	for (i = 0; i < MGL_MAX_VERTEX_UNITS; i++)
	{
		context->CurrentWeight[i] = 0.0f;
		context->CurrentMatrixIndex[i] = 0;
	}
	context->CurrentWeight[0] = 1.0f;     /* GL: the current weight is (1, 0, 0, 0) */
	context->WeightArraySize = MGL_MAX_VERTEX_UNITS;
	context->WeightArrayType = GL_FLOAT;
	context->WeightArrayStride = 0;
	context->WeightArrayPointer = NULL;
	context->WeightBuffer = 0;
	context->MatrixIndexArraySize = 0;
	context->MatrixIndexArrayType = GL_UNSIGNED_BYTE;
	context->MatrixIndexArrayStride = 0;
	context->MatrixIndexArrayPointer = NULL;
	context->MatrixIndexBuffer = 0;
	for (i = 0; i < MGL_MAX_VERTEX_UNITS - 1; i++)
	{
		context->ModelViewNNr[i] = 0;
		for (k = 0; k < 2; k++)
			p_Identity(&context->ModelViewN[i][k]);
	}
	for (i = 0; i < MGL_MAX_PALETTE_MATRICES; i++)
	{
		context->PaletteNr[i] = 0;
		for (k = 0; k < 2; k++)
			p_Identity(&context->Palette[i][k]);
	}
}

/* The current matrix of a palette or GL_MODELVIEW1-3_ARB mode, or the other
 * of its pair. */
Matrix *p_Matrix(GLcontext context, int other)
{
	GLenum mode = context->CurrentMatrixMode;
	int i;

	if (mode == GL_MATRIX_PALETTE_ARB)
	{
		i = context->CurrentPaletteMatrix;
		return &context->Palette[i][other ? !context->PaletteNr[i] : context->PaletteNr[i]];
	}
	i = (mode == GL_MODELVIEW1_ARB) ? 0 : ((mode == GL_MODELVIEW2_ARB) ? 1 : 2);
	return &context->ModelViewN[i][other ? !context->ModelViewNNr[i] : context->ModelViewNNr[i]];
}

void p_Switch(GLcontext context)
{
	GLenum mode = context->CurrentMatrixMode;
	int i;

	if (mode == GL_MATRIX_PALETTE_ARB)
	{
		i = context->CurrentPaletteMatrix;
		context->PaletteNr[i] = !context->PaletteNr[i];
		return;
	}
	i = (mode == GL_MODELVIEW1_ARB) ? 0 : ((mode == GL_MODELVIEW2_ARB) ? 1 : 2);
	context->ModelViewNNr[i] = !context->ModelViewNNr[i];
}

/* The matrix blend unit i uses for palette entry `index`: the palette's, or
 * GL_MODELVIEWi_ARB's (unit 0: the modelview) under vertex blending alone. */
const Matrix *p_UnitMatrix(GLcontext context, int unit, int index)
{
	if (context->MatrixPalette_State)
	{
		if (index < 0 || index >= MGL_MAX_PALETTE_MATRICES)
			index = 0;
		return &context->Palette[index][context->PaletteNr[index]];
	}
	if (unit == 0)
		return CurrentMV;
	return &context->ModelViewN[unit - 1][context->ModelViewNNr[unit - 1]];
}

/* glEnable / glDisable: TRUE when `cap` is one of these. */
GLboolean p_Enable(GLcontext context, GLenum cap, GLboolean flag)
{
	switch (cap)
	{
		case GL_VERTEX_BLEND_ARB:     context->VertexBlend_State = flag;    break;
		case GL_MATRIX_PALETTE_ARB:   context->MatrixPalette_State = flag;  break;
		case GL_WEIGHT_SUM_UNITY_ARB: context->WeightSumUnity_State = flag; break;
		default:                      return GL_FALSE;
	}
	context->PaletteDirty = GL_TRUE;
	return GL_TRUE;
}

/* glEnableClientState / glDisableClientState: TRUE when `array` is one of
 * these. */
GLboolean p_ClientState(GLcontext context, GLenum array, GLboolean flag)
{
	switch (array)
	{
		case GL_WEIGHT_ARRAY_ARB:       context->WeightArray_State = flag;      return GL_TRUE;
		case GL_MATRIX_INDEX_ARRAY_ARB: context->MatrixIndexArray_State = flag; return GL_TRUE;
		default:                        return GL_FALSE;
	}
}

/* glGet: the number of values written to v, 0 when pname is not one of
 * these. */
int p_Query(GLcontext context, GLenum pname, GLfloat *v)
{
	const Matrix *m;
	int i;

	switch (pname)
	{
		case GL_VERTEX_BLEND_ARB:     v[0] = (GLfloat)context->VertexBlend_State;    return 1;
		case GL_WEIGHT_SUM_UNITY_ARB: v[0] = (GLfloat)context->WeightSumUnity_State; return 1;
		/* The matrices: GL_MATRIX_PALETTE_ARB is the current palette matrix
		 * (its enable is glIsEnabled's), GL_MODELVIEW0-3_ARB the units'. */
		case GL_MATRIX_PALETTE_ARB:
			i = context->CurrentPaletteMatrix;
			m = &context->Palette[i][context->PaletteNr[i]];
			for (i = 0; i < 16; i++) v[i] = m->v[i];
			return 16;
		case GL_MODELVIEW0_ARB:
			m = CurrentMV;
			for (i = 0; i < 16; i++) v[i] = m->v[i];
			return 16;
		case GL_MODELVIEW1_ARB:
		case GL_MODELVIEW2_ARB:
		case GL_MODELVIEW3_ARB:
			i = (pname == GL_MODELVIEW1_ARB) ? 0 : ((pname == GL_MODELVIEW2_ARB) ? 1 : 2);
			m = &context->ModelViewN[i][context->ModelViewNNr[i]];
			for (i = 0; i < 16; i++) v[i] = m->v[i];
			return 16;
		case GL_WEIGHT_ARRAY_ARB:     v[0] = (GLfloat)context->WeightArray_State;    return 1;
		case GL_MATRIX_INDEX_ARRAY_ARB:
			v[0] = (GLfloat)context->MatrixIndexArray_State;
			return 1;
		case GL_MAX_VERTEX_UNITS_ARB:     v[0] = (GLfloat)MGL_MAX_VERTEX_UNITS;       return 1;
		case GL_ACTIVE_VERTEX_UNITS_ARB:  v[0] = (GLfloat)context->ActiveVertexUnits; return 1;
		case GL_MAX_PALETTE_MATRICES_ARB: v[0] = (GLfloat)MGL_MAX_PALETTE_MATRICES;   return 1;
		case GL_MAX_MATRIX_PALETTE_STACK_DEPTH_ARB: v[0] = 1.0f;                       return 1;
		case GL_CURRENT_PALETTE_MATRIX_ARB:
			v[0] = (GLfloat)context->CurrentPaletteMatrix;
			return 1;
		case GL_CURRENT_WEIGHT_ARB:
			for (i = 0; i < MGL_MAX_VERTEX_UNITS; i++)
				v[i] = context->CurrentWeight[i];
			return MGL_MAX_VERTEX_UNITS;
		case GL_CURRENT_MATRIX_INDEX_ARB:
			for (i = 0; i < MGL_MAX_VERTEX_UNITS; i++)
				v[i] = (GLfloat)context->CurrentMatrixIndex[i];
			return MGL_MAX_VERTEX_UNITS;
		case GL_WEIGHT_ARRAY_SIZE_ARB:   v[0] = (GLfloat)context->WeightArraySize;   return 1;
		case GL_WEIGHT_ARRAY_TYPE_ARB:   v[0] = (GLfloat)context->WeightArrayType;   return 1;
		case GL_WEIGHT_ARRAY_STRIDE_ARB: v[0] = (GLfloat)context->WeightArrayStride; return 1;
		case GL_WEIGHT_ARRAY_BUFFER_BINDING_ARB: v[0] = (GLfloat)context->WeightBuffer; return 1;
		case GL_MATRIX_INDEX_ARRAY_SIZE_ARB:   v[0] = (GLfloat)context->MatrixIndexArraySize;   return 1;
		case GL_MATRIX_INDEX_ARRAY_TYPE_ARB:   v[0] = (GLfloat)context->MatrixIndexArrayType;   return 1;
		case GL_MATRIX_INDEX_ARRAY_STRIDE_ARB: v[0] = (GLfloat)context->MatrixIndexArrayStride; return 1;
		default:
			return 0;
	}
}

/* glGetPointerv. */
GLboolean p_Pointer(GLcontext context, GLenum pname, GLvoid **params)
{
	switch (pname)
	{
		case GL_WEIGHT_ARRAY_POINTER_ARB:       *params = (GLvoid *)context->WeightArrayPointer;      return GL_TRUE;
		case GL_MATRIX_INDEX_ARRAY_POINTER_ARB: *params = (GLvoid *)context->MatrixIndexArrayPointer; return GL_TRUE;
		default:                                return GL_FALSE;
	}
}

/* ---- GL_ARB_vertex_blend ---- */

/* The first `size` weights; the rest are 0, except that under
 * GL_WEIGHT_SUM_UNITY_ARB weight `size` is 1 minus the others
 * (ARB_vertex_blend 2.7), so a full set is then an error. */
static void p_SetWeights(GLcontext context, GLint size, const GLfloat *w)
{
	GLfloat sum = 0.0f;
	int i;

	if (size < 1 || size > MGL_MAX_VERTEX_UNITS || w == NULL ||
	    (context->WeightSumUnity_State && size == MGL_MAX_VERTEX_UNITS))
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	/* A list being compiled records it (dlist.c); under GL_COMPILE it does
	 * not run. The replay runs it again, so GL_WEIGHT_SUM_UNITY_ARB is the
	 * one in force then. */
	if (g_mglv3d_dl_record && dl_RecordSkin(context, 0, size, w, NULL))
		return;
	if (context->CurrentPrimitive != GL_BASE && context->VertexBlend_State)
		d_SkinLog(context, 0);
	for (i = 0; i < MGL_MAX_VERTEX_UNITS; i++)
	{
		context->CurrentWeight[i] = i < size ? w[i] : 0.0f;
		if (i < size)
			sum += w[i];
	}
	if (context->WeightSumUnity_State)
		context->CurrentWeight[size] = 1.0f - sum;
	if (context->CurrentPrimitive != GL_BASE && context->VertexBlend_State)
		d_SkinLog(context, 1);
}

/* Integer weights convert as colours do (GL 1.1 table 2.6): unsigned to
 * [0,1], signed to [-1,1]. */
void GLWeightbvARB(GLcontext context, GLint size, const GLbyte *weights)
{
	GLfloat w[MGL_MAX_VERTEX_UNITS];
	int i;

	for (i = 0; weights && i < size && i < MGL_MAX_VERTEX_UNITS; i++)
		w[i] = (2.0f * (GLfloat)weights[i] + 1.0f) / 255.0f;
	p_SetWeights(context, size, weights ? w : NULL);
}

void GLWeightsvARB(GLcontext context, GLint size, const GLshort *weights)
{
	GLfloat w[MGL_MAX_VERTEX_UNITS];
	int i;

	for (i = 0; weights && i < size && i < MGL_MAX_VERTEX_UNITS; i++)
		w[i] = (2.0f * (GLfloat)weights[i] + 1.0f) / 65535.0f;
	p_SetWeights(context, size, weights ? w : NULL);
}

void GLWeightivARB(GLcontext context, GLint size, const GLint *weights)
{
	GLfloat w[MGL_MAX_VERTEX_UNITS];
	int i;

	for (i = 0; weights && i < size && i < MGL_MAX_VERTEX_UNITS; i++)
		w[i] = (GLfloat)((2.0 * (double)weights[i] + 1.0) / 4294967295.0);
	p_SetWeights(context, size, weights ? w : NULL);
}

void GLWeightfvARB(GLcontext context, GLint size, const GLfloat *weights)
{
	p_SetWeights(context, size, weights);
}

void GLWeightdvARB(GLcontext context, GLint size, const GLdouble *weights)
{
	GLfloat w[MGL_MAX_VERTEX_UNITS];
	int i;

	for (i = 0; weights && i < size && i < MGL_MAX_VERTEX_UNITS; i++)
		w[i] = (GLfloat)weights[i];
	p_SetWeights(context, size, weights ? w : NULL);
}

void GLWeightubvARB(GLcontext context, GLint size, const GLubyte *weights)
{
	GLfloat w[MGL_MAX_VERTEX_UNITS];
	int i;

	for (i = 0; weights && i < size && i < MGL_MAX_VERTEX_UNITS; i++)
		w[i] = (GLfloat)weights[i] / 255.0f;
	p_SetWeights(context, size, weights ? w : NULL);
}

void GLWeightusvARB(GLcontext context, GLint size, const GLushort *weights)
{
	GLfloat w[MGL_MAX_VERTEX_UNITS];
	int i;

	for (i = 0; weights && i < size && i < MGL_MAX_VERTEX_UNITS; i++)
		w[i] = (GLfloat)weights[i] / 65535.0f;
	p_SetWeights(context, size, weights ? w : NULL);
}

void GLWeightuivARB(GLcontext context, GLint size, const GLuint *weights)
{
	GLfloat w[MGL_MAX_VERTEX_UNITS];
	int i;

	for (i = 0; weights && i < size && i < MGL_MAX_VERTEX_UNITS; i++)
		w[i] = (GLfloat)((double)weights[i] / 4294967295.0);
	p_SetWeights(context, size, weights ? w : NULL);
}

/* An array from a bound GL_ARRAY_BUFFER records the buffer and the offset
 * (pointer); the draw resolves them. */
void GLWeightPointerARB(GLcontext context, GLint size, GLenum type, GLsizei stride, const GLvoid *pointer)
{
	if (context->CurrentPrimitive != GL_BASE) { GLFlagError(context, 1, GL_INVALID_OPERATION); return; }
	if (size < 1 || size > MGL_MAX_VERTEX_UNITS || stride < 0 ||
	    (context->WeightSumUnity_State && size == MGL_MAX_VERTEX_UNITS))
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	switch (type)
	{
		case GL_BYTE: case GL_UNSIGNED_BYTE: case GL_SHORT: case GL_UNSIGNED_SHORT:
		case GL_INT: case GL_UNSIGNED_INT: case GL_FLOAT: case GL_DOUBLE:
			break;
		default:
			GLFlagError(context, 1, GL_INVALID_ENUM);
			return;
	}
	context->WeightArraySize = size;
	context->WeightArrayType = type;
	context->WeightArrayStride = stride;
	context->WeightArrayPointer = pointer;
	context->WeightBuffer = context->ArrayBufferBinding;
}

void GLVertexBlendARB(GLcontext context, GLint count)
{
	if (context->CurrentPrimitive != GL_BASE) { GLFlagError(context, 1, GL_INVALID_OPERATION); return; }
	if (count < 1 || count > MGL_MAX_VERTEX_UNITS)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	context->ActiveVertexUnits = count;
}

/* ---- GL_ARB_matrix_palette ---- */

void GLCurrentPaletteMatrixARB(GLcontext context, GLint index)
{
	if (context->CurrentPrimitive != GL_BASE) { GLFlagError(context, 1, GL_INVALID_OPERATION); return; }
	if (index < 0 || index >= MGL_MAX_PALETTE_MATRICES)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	context->CurrentPaletteMatrix = index;
}

static void p_SetIndices(GLcontext context, GLint size, const GLuint *idx)
{
	int i;

	if (size < 1 || size > MGL_MAX_VERTEX_UNITS)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (g_mglv3d_dl_record && dl_RecordSkin(context, 1, size, NULL, idx))
		return;
	if (context->CurrentPrimitive != GL_BASE && context->VertexBlend_State)
		d_SkinLog(context, 0);
	for (i = 0; i < size; i++)
		context->CurrentMatrixIndex[i] = (GLubyte)(idx[i] < MGL_MAX_PALETTE_MATRICES ? idx[i] : 0);
	if (context->CurrentPrimitive != GL_BASE && context->VertexBlend_State)
		d_SkinLog(context, 1);
}

void GLMatrixIndexubvARB(GLcontext context, GLint size, const GLubyte *indices)
{
	GLuint v[MGL_MAX_VERTEX_UNITS];
	int i;

	if (!indices) { GLFlagError(context, 1, GL_INVALID_VALUE); return; }
	for (i = 0; i < size && i < MGL_MAX_VERTEX_UNITS; i++)
		v[i] = indices[i];
	p_SetIndices(context, size, v);
}

void GLMatrixIndexusvARB(GLcontext context, GLint size, const GLushort *indices)
{
	GLuint v[MGL_MAX_VERTEX_UNITS];
	int i;

	if (!indices) { GLFlagError(context, 1, GL_INVALID_VALUE); return; }
	for (i = 0; i < size && i < MGL_MAX_VERTEX_UNITS; i++)
		v[i] = indices[i];
	p_SetIndices(context, size, v);
}

void GLMatrixIndexuivARB(GLcontext context, GLint size, const GLuint *indices)
{
	if (!indices) { GLFlagError(context, 1, GL_INVALID_VALUE); return; }
	p_SetIndices(context, size, indices);
}

void GLMatrixIndexPointerARB(GLcontext context, GLint size, GLenum type, GLsizei stride, const GLvoid *pointer)
{
	if (context->CurrentPrimitive != GL_BASE) { GLFlagError(context, 1, GL_INVALID_OPERATION); return; }
	if (size < 1 || size > MGL_MAX_VERTEX_UNITS || stride < 0)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (type != GL_UNSIGNED_BYTE && type != GL_UNSIGNED_SHORT && type != GL_UNSIGNED_INT)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	context->MatrixIndexArraySize = size;
	context->MatrixIndexArrayType = type;
	context->MatrixIndexArrayStride = stride;
	context->MatrixIndexArrayPointer = pointer;
	context->MatrixIndexBuffer = context->ArrayBufferBinding;
}
