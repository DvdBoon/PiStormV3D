/*
 * (C) 2026 Dennis van der Boon
 *
 * This file is part of the MiniGLV3D library project
 * See the file Licence.txt for more details
 */

/* Vertex blending and matrix palettes (palette.c): what the rest of the
 * driver calls. p_Matrix and p_Switch are in context.h, for its matrix
 * macros. */

#ifndef MGL_PALETTE_H
#define MGL_PALETTE_H

void          p_Init(GLcontext context);
const Matrix *p_UnitMatrix(GLcontext context, int unit, int index);
GLboolean     p_Enable(GLcontext context, GLenum cap, GLboolean flag);
GLboolean     p_ClientState(GLcontext context, GLenum array, GLboolean flag);
int           p_Query(GLcontext context, GLenum pname, GLfloat *v);
GLboolean     p_Pointer(GLcontext context, GLenum pname, GLvoid **params);

#endif
