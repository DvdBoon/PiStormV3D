/*
 * Buffer objects (GL_ARB_vertex_buffer_object, GL 1.5): glGenBuffers,
 * glBindBuffer, glBufferData, glBufferSubData, glDeleteBuffers, glIsBuffer,
 * glGetBufferParameteriv, glMapBuffer, glUnmapBuffer.
 *
 * MIT licence for this file's own code; it is linked into a library under
 * the Hyperion MiniGL Open Source License.
 *
 * THE DATA LIVES IN CPU MEMORY, and a pointer into a buffer is RESOLVED WHEN
 * IT IS SET. With a GL_ARRAY_BUFFER bound, gl*Pointer's "pointer" is an
 * offset; GLVertexPointer and the others turn it into base + offset before
 * storing it (vbo_ResolveArray), so every reader of ArrayPointer -- the
 * gathers, the locked-array path, GLArrayElement's snapshots -- works on
 * what is to it an ordinary client array. Each array slot also
 * remembers which buffer and offset it came from (the *ArrayBuffer and
 * *ArrayOffset fields at the end of GLcontext), so a glBufferData that moves
 * the data re-points every slot that reads it (vbo_Rebase), and
 * glDeleteBuffers can detach them.
 *
 * GL_ELEMENT_ARRAY_BUFFER is resolved at draw time instead (GLDrawElements,
 * vbo_ResolveIndices): the indices are an argument, not stored state.
 *
 * Names are indices + 1 into context->BufferObjects, which grows by doubling.
 * Name 0 is "no buffer", as in GL.
 */

#include "sysinc.h"
#include "../../backend/include/v3d_device.h"
#include "../../backend/include/v3d_texture.h"
#include "../../backend/hw/v3d_debug.h"
#include <stdlib.h>
#include <string.h>

extern void MGLFlushPendingRender(GLcontext context);   /* context.c */
extern void gl_ParkListFull(GLcontext context);         /* context.c */

extern unsigned long g_mglv3d_lock_epoch;   /* vertexelements.c */

#define VBO_SLOT_VERTEX     0
#define VBO_SLOT_COLOR      1
#define VBO_SLOT_TEXCOORD   2
#define VBO_SLOT_TEXCOORD1  3
#define VBO_SLOT_NORMAL     4

static MGLBufferObject *vbo_Get(GLcontext context, GLuint name)
{
	if (name == 0 || name > context->BufferSlots)
		return NULL;
	if (!context->BufferObjects[name - 1].used)
		return NULL;
	return &context->BufferObjects[name - 1];
}

static MGLBufferObject *vbo_Bound(GLcontext context, GLenum target)
{
	switch (target)
	{
		case GL_ARRAY_BUFFER:
			return vbo_Get(context, context->ArrayBufferBinding);
		case GL_ELEMENT_ARRAY_BUFFER:
			return vbo_Get(context, context->ElementArrayBufferBinding);
		default:
			return NULL;
	}
}

static GLboolean vbo_TargetOk(GLenum target)
{
	return target == GL_ARRAY_BUFFER || target == GL_ELEMENT_ARRAY_BUFFER;
}

/* The slot's stored pointer, written through to the field the draw path
 * reads. */
static void vbo_StoreSlot(GLcontext context, int slot, const GLvoid *p)
{
	switch (slot)
	{
		case VBO_SLOT_VERTEX:    context->ArrayPointer.verts      = (GLubyte *)p; break;
		case VBO_SLOT_COLOR:     context->ArrayPointer.colors     = (GLubyte *)p; break;
		case VBO_SLOT_TEXCOORD:  context->ArrayPointer.texcoords  = (GLubyte *)p; break;
		case VBO_SLOT_TEXCOORD1: context->ArrayPointer.texcoords1 = (GLubyte *)p; break;
		case VBO_SLOT_NORMAL:    context->NormalArrayPointer      = p;            break;
	}
}

/*
 * Called by every gl*Pointer before it stores its pointer: records which
 * buffer the slot reads (0 for a client array) and returns the pointer to
 * store. With no buffer bound the pointer is returned as given.
 */
const GLvoid *vbo_ResolveArray(GLcontext context, int slot, const GLvoid *pointer)
{
	MGLBufferObject *b = vbo_Get(context, context->ArrayBufferBinding);

	context->ArrayBufferOf[slot] = b ? context->ArrayBufferBinding : 0;
	context->ArrayOffsetOf[slot] = (GLintptr)pointer;
	if (!b)
		return pointer;
	/* A buffer with no store yet: the slot reads nothing until glBufferData
	 * gives it one (vbo_Rebase re-points it then). */
	if (!b->data)
		return NULL;
	return b->data + (GLintptr)pointer;
}

static const GLvoid *vbo_LoadSlot(GLcontext context, int slot)
{
	switch (slot)
	{
		case VBO_SLOT_VERTEX:    return context->ArrayPointer.verts;
		case VBO_SLOT_COLOR:     return context->ArrayPointer.colors;
		case VBO_SLOT_TEXCOORD:  return context->ArrayPointer.texcoords;
		case VBO_SLOT_TEXCOORD1: return context->ArrayPointer.texcoords1;
		default:                 return context->NormalArrayPointer;
	}
}

/*
 * glInterleavedArrays sets the vertex, colour and texcoord slots -- and the
 * normal slot, for the formats with a normal -- from one pointer at
 * different offsets (vbo_ResolveArray recorded only the base, for the
 * vertex slot). Called after it has stored them: each slot it set from the
 * bound buffer gets its own offset; the others read no buffer. The normal
 * slot only when the format set it (GLCS_NORMAL, which glInterleavedArrays
 * assigns outright): otherwise it is glNormalPointer's, left alone.
 */
void vbo_RecordInterleaved(GLcontext context)
{
	MGLBufferObject *b = vbo_Get(context, context->ArrayBufferBinding);
	int slot;

	for (slot = VBO_SLOT_VERTEX; slot <= VBO_SLOT_NORMAL; slot++)
	{
		const GLubyte *p;

		if (slot == VBO_SLOT_TEXCOORD1)
			continue;
		if (slot == VBO_SLOT_NORMAL && !(context->ClientState & GLCS_NORMAL))
			continue;
		p = vbo_LoadSlot(context, slot);

		if (b && p && p >= b->data && p < b->data + b->capacity)
		{
			context->ArrayBufferOf[slot] = context->ArrayBufferBinding;
			context->ArrayOffsetOf[slot] = p - b->data;
		}
		else
			context->ArrayBufferOf[slot] = 0;
	}
}

/* The indices argument of glDrawElements with an element buffer bound. */
const GLvoid *vbo_ResolveIndices(GLcontext context, const GLvoid *indices)
{
	MGLBufferObject *b = vbo_Get(context, context->ElementArrayBufferBinding);

	if (!b)
		return indices;
	if (!b->data)
		return NULL;
	return b->data + (GLintptr)indices;
}

/* The offset glGetPointerv reports for a slot that reads a buffer, as GL
 * defines it; NULL when the slot is a client array (the caller answers). */
GLboolean vbo_SlotOffset(GLcontext context, int slot, GLvoid **params)
{
	if (!context->ArrayBufferOf[slot])
		return GL_FALSE;
	*params = (GLvoid *)context->ArrayOffsetOf[slot];
	return GL_TRUE;
}

/* Re-point every array slot that reads buffer `name` (its data moved), or
 * detach them (deleted: the slot then reads nothing, and the draw drops). */
static void vbo_Rebase(GLcontext context, GLuint name, GLboolean deleted)
{
	MGLBufferObject *b = vbo_Get(context, name);
	int slot;

	for (slot = 0; slot < MGL_VBO_SLOTS; slot++)
	{
		if (context->ArrayBufferOf[slot] != name)
			continue;
		if (deleted || !b || !b->data)
		{
			vbo_StoreSlot(context, slot, NULL);
			if (deleted)
				context->ArrayBufferOf[slot] = 0;
		}
		else
			vbo_StoreSlot(context, slot, b->data + context->ArrayOffsetOf[slot]);
	}
	/* A deleted buffer leaves the weight and matrix-index arrays reading
	 * nothing too. */
	if (deleted)
	{
		if (context->WeightBuffer == name)
			context->WeightBuffer = 0;
		if (context->MatrixIndexBuffer == name)
			context->MatrixIndexBuffer = 0;
	}
	/* The locked-array path keys its packed positions on the position
	 * pointer's epoch, not its address. */
	g_mglv3d_lock_epoch++;
}

/*
 * THE GPU COPY. The GPU reads attributes little-endian
 * and the store is the program's big-endian data, so a draw that reads the
 * buffer directly needs a copy with every 32-bit word byte-swapped -- right
 * for every 4-byte component (GL_FLOAT, and GL_INT, which the direct path
 * does not take), at any offset and stride, so one copy serves every
 * attribute the buffer holds. Made at the first direct draw after a change
 * (version != gpu_version), never on glBufferData itself: a buffer only ever
 * drawn through the gathers never gets one.
 *
 * A copy the GPU may still read is never written or freed in place. The old
 * block is parked (v3d_texture_park_mem: released once a render wait has
 * retired the command list naming it) and a new one allocated. A full park
 * list is released first (gl_ParkListFull: the open job presented, the list
 * drained), and the block freed only if it still cannot park. New copies come from
 * v3d_mem_alloc_uncleared: every copy overwrites its whole block.
 */
static void vbo_MemRelease(GLcontext context, v3d_mem *m, GLboolean gpu_idle)
{
	if (!m->hostptr)
		return;
	if (gpu_idle)
		v3d_mem_free(&context->device, m);
	else if (v3d_texture_park_mem(&context->device, m) != 0)
	{
		gl_ParkListFull(context);
		if (v3d_texture_park_mem(&context->device, m) != 0)
			v3d_mem_free(&context->device, m);
	}
	m->hostptr = 0;
}

static void vbo_GpuRelease(GLcontext context, MGLBufferObject *b, GLboolean gpu_idle)
{
	vbo_MemRelease(context, &b->gpu, gpu_idle);
	vbo_MemRelease(context, &b->idx_gpu, gpu_idle);
	vbo_MemRelease(context, &b->raw, gpu_idle);
}

static const GLubyte *vbo_GpuCopy(GLcontext context, MGLBufferObject *b)
{
	ULONG len, n, i;
	ULONG *w;

	if (!b->data || b->size <= 0 || b->mapped)
		return NULL;
	if (b->gpu.hostptr && b->gpu_version == b->version)
		return (const GLubyte *)b->gpu.hostptr;

	vbo_MemRelease(context, &b->gpu, GL_FALSE);
	len = ((ULONG)b->size + 3) & ~3UL;
	if (v3d_mem_alloc_uncleared(&context->device, &b->gpu, len) != 0)
	{
		b->gpu.hostptr = 0;
		return NULL;
	}
	memcpy(b->gpu.hostptr, b->data, b->size);
	w = (ULONG *)b->gpu.hostptr;
	n = len / 4;
	for (i = 0; i < n; i++)
		w[i] = LE32(w[i]);
	b->gpu_version = b->version;
	return (const GLubyte *)b->gpu.hostptr;
}

/*
 * The GPU address a direct draw reads array slot `slot` from: the buffer's
 * GPU copy plus the slot's offset. NULL when the slot is a client array or
 * the copy cannot be made; the draw then takes the gathers.
 */
/* A buffer's own store at an offset, for CPU readers of an array set while it was
 * bound (draw.c, d_SkinDraw); NULL when it has none. */
const GLubyte *vbo_DataAt(GLcontext context, GLuint name, GLintptr offset)
{
	MGLBufferObject *b = vbo_Get(context, name);

	return (b && b->data) ? b->data + offset : NULL;
}

const GLubyte *vbo_GpuSlot(GLcontext context, int slot)
{
	MGLBufferObject *b = vbo_Get(context, context->ArrayBufferOf[slot]);
	const GLubyte *base;

	if (!b)
		return NULL;
	base = vbo_GpuCopy(context, b);
	if (!base || context->ArrayOffsetOf[slot] < 0 || context->ArrayOffsetOf[slot] >= b->size)
		return NULL;
	return base + context->ArrayOffsetOf[slot];
}

/*
 * The byte attributes' copy: the store unswapped, since a byte has no byte
 * order and the swapped copy would reverse an RGBA colour. Made and released
 * like the swapped one, at the first direct draw that reads a colour from the
 * buffer after a change.
 */
static const GLubyte *vbo_GpuRaw(GLcontext context, MGLBufferObject *b)
{
	ULONG len;

	if (!b->data || b->size <= 0 || b->mapped)
		return NULL;
	if (b->raw.hostptr && b->raw_version == b->version)
		return (const GLubyte *)b->raw.hostptr;

	vbo_MemRelease(context, &b->raw, GL_FALSE);
	len = ((ULONG)b->size + 3) & ~3UL;
	if (v3d_mem_alloc_uncleared(&context->device, &b->raw, len) != 0)
	{
		b->raw.hostptr = 0;
		return NULL;
	}
	memcpy(b->raw.hostptr, b->data, b->size);
	b->raw_version = b->version;
	return (const GLubyte *)b->raw.hostptr;
}

/*
 * The weight and matrix-index arrays (palette.c) record a buffer name and an
 * offset of their own rather than an array slot: these are vbo_GpuSlot,
 * vbo_GpuRawSlot and vbo_SlotVertices for such a pair.
 */
const GLubyte *vbo_GpuAt(GLcontext context, GLuint name, GLintptr offset)
{
	MGLBufferObject *b = vbo_Get(context, name);
	const GLubyte *base;

	if (!b || offset < 0 || offset >= b->size)
		return NULL;
	base = vbo_GpuCopy(context, b);
	return base ? base + offset : NULL;
}

const GLubyte *vbo_GpuRawAt(GLcontext context, GLuint name, GLintptr offset)
{
	MGLBufferObject *b = vbo_Get(context, name);
	const GLubyte *base;

	if (!b || offset < 0 || offset >= b->size)
		return NULL;
	base = vbo_GpuRaw(context, b);
	return base ? base + offset : NULL;
}

ULONG vbo_VerticesAt(GLcontext context, GLuint name, GLintptr offset, ULONG step, ULONG bytes_per_vertex)
{
	MGLBufferObject *b = vbo_Get(context, name);
	ULONG left;

	if (!b || offset < 0 || offset >= b->size)
		return 0;
	left = (ULONG)(b->size - offset);
	if (left < bytes_per_vertex)
		return 0;
	if (step == 0)
		return 0x1000000UL;
	return (left - bytes_per_vertex) / step + 1;
}

/* vbo_GpuSlot for a byte attribute: the address in the unswapped copy. */
const GLubyte *vbo_GpuRawSlot(GLcontext context, int slot)
{
	MGLBufferObject *b = vbo_Get(context, context->ArrayBufferOf[slot]);
	const GLubyte *base;

	if (!b)
		return NULL;
	base = vbo_GpuRaw(context, b);
	if (!base || context->ArrayOffsetOf[slot] < 0 || context->ArrayOffsetOf[slot] >= b->size)
		return NULL;
	return base + context->ArrayOffsetOf[slot];
}

/*
 * The bound GL_ELEMENT_ARRAY_BUFFER as the GPU reads indices of `type`
 * bytes as they are, shorts and ints byte-swapped, in
 * the buffer's own layout, so the program's offset holds in the copy too.
 * Made at the first indexed direct draw after a change, released like the
 * vertex copy. Returns 0 (the draw takes the gathers) for an offset that is
 * not a multiple of the index size or indices running past the store.
 */
int vbo_GpuIndices(GLcontext context, GLenum type, GLintptr offset, GLsizei count,
                   ULONG *base, ULONG *size)
{
	MGLBufferObject *b = vbo_Get(context, context->ElementArrayBufferBinding);
	ULONG esize = (type == GL_UNSIGNED_BYTE) ? 1 : (type == GL_UNSIGNED_SHORT) ? 2 : 4;
	ULONG len, i;

	if (!b || !b->data || b->size <= 0 || b->mapped)
		return 0;
	if (offset < 0 || (ULONG)offset % esize != 0 || (ULONG)offset + (ULONG)count * esize > (ULONG)b->size)
		return 0;
	if (!b->idx_gpu.hostptr || b->idx_version != b->version || b->idx_type != type)
	{
		vbo_MemRelease(context, &b->idx_gpu, GL_FALSE);
		len = ((ULONG)b->size + 3) & ~3UL;
		if (v3d_mem_alloc_uncleared(&context->device, &b->idx_gpu, len) != 0)
		{
			b->idx_gpu.hostptr = 0;
			return 0;
		}
		memcpy(b->idx_gpu.hostptr, b->data, b->size);
		if (esize == 2)
		{
			UWORD *s = (UWORD *)b->idx_gpu.hostptr;
			for (i = 0; i < len / 2; i++)
				s[i] = LE16(s[i]);
		}
		else if (esize == 4)
		{
			ULONG *w = (ULONG *)b->idx_gpu.hostptr;
			for (i = 0; i < len / 4; i++)
				w[i] = LE32(w[i]);
		}
		b->idx_version = b->version;
		b->idx_type = type;
	}
	*base = (ULONG)b->idx_gpu.hostptr;
	*size = (ULONG)b->idx_gpu.size;
	return 1;
}

/* How many whole vertices of `step` bytes array slot `slot` can read from
 * its buffer: the attribute record's maximum index is one less. */
ULONG vbo_SlotVertices(GLcontext context, int slot, ULONG step, ULONG bytes_per_vertex)
{
	MGLBufferObject *b = vbo_Get(context, context->ArrayBufferOf[slot]);
	ULONG left;

	if (!b || context->ArrayOffsetOf[slot] < 0 || context->ArrayOffsetOf[slot] >= b->size)
		return 0;
	left = (ULONG)(b->size - context->ArrayOffsetOf[slot]);
	if (left < bytes_per_vertex)
		return 0;
	if (step == 0)
		return 0x1000000UL;   /* every vertex reads the same one */
	return (left - bytes_per_vertex) / step + 1;
}

void GLGenBuffers(GLcontext context, GLsizei n, GLuint *buffers)
{
	GLuint i, found = 0;

	if (n < 0)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (!buffers)
		return;

	for (i = 0; i < context->BufferSlots && found < (GLuint)n; i++)
	{
		if (!context->BufferObjects[i].used)
		{
			memset(&context->BufferObjects[i], 0, sizeof(MGLBufferObject));
			context->BufferObjects[i].used = GL_TRUE;
			context->BufferObjects[i].usage = GL_STATIC_DRAW;
			buffers[found++] = i + 1;
		}
	}
	while (found < (GLuint)n)
	{
		GLuint grow = context->BufferSlots ? context->BufferSlots * 2 : 64;
		MGLBufferObject *nb = malloc(sizeof(MGLBufferObject) * grow);

		if (!nb)
		{
			GLFlagError(context, 1, GL_OUT_OF_MEMORY);
			while (found < (GLuint)n)
				buffers[found++] = 0;
			return;
		}
		memset(nb, 0, sizeof(MGLBufferObject) * grow);
		if (context->BufferObjects)
		{
			memcpy(nb, context->BufferObjects, sizeof(MGLBufferObject) * context->BufferSlots);
			free(context->BufferObjects);
		}
		context->BufferObjects = nb;
		for (i = context->BufferSlots; i < grow && found < (GLuint)n; i++)
		{
			context->BufferObjects[i].used = GL_TRUE;
			context->BufferObjects[i].usage = GL_STATIC_DRAW;
			buffers[found++] = i + 1;
		}
		context->BufferSlots = grow;
	}
}

void GLDeleteBuffers(GLcontext context, GLsizei n, const GLuint *buffers)
{
	GLsizei i;

	if (n < 0)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (!buffers)
		return;

	for (i = 0; i < n; i++)
	{
		GLuint name = buffers[i];
		MGLBufferObject *b = vbo_Get(context, name);

		if (!b)
			continue;   /* GL: unused names and 0 are silently ignored */
		if (context->ArrayBufferBinding == name)
			context->ArrayBufferBinding = 0;
		if (context->ElementArrayBufferBinding == name)
			context->ElementArrayBufferBinding = 0;
		vbo_Rebase(context, name, GL_TRUE);
		vbo_GpuRelease(context, b, GL_FALSE);
		if (b->data)
			free(b->data);
		memset(b, 0, sizeof(MGLBufferObject));
	}
}

GLboolean GLIsBuffer(GLcontext context, GLuint buffer)
{
	return vbo_Get(context, buffer) ? GL_TRUE : GL_FALSE;
}

/*
 * GL 1.5 lets any unused name be bound and creates the object then; this
 * accepts only names glGenBuffers returned (GL_INVALID_OPERATION otherwise),
 * which is what every program does and keeps the table dense.
 */
void GLBindBuffer(GLcontext context, GLenum target, GLuint buffer)
{
	if (!vbo_TargetOk(target))
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	if (buffer != 0 && !vbo_Get(context, buffer))
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	if (target == GL_ARRAY_BUFFER)
		context->ArrayBufferBinding = buffer;
	else
		context->ElementArrayBufferBinding = buffer;
}

void GLBufferData(GLcontext context, GLenum target, GLsizeiptr size, const GLvoid *data, GLenum usage)
{
	MGLBufferObject *b;
	GLuint name;

	if (!vbo_TargetOk(target))
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	if (size < 0)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	switch (usage)
	{
		case GL_STREAM_DRAW: case GL_STREAM_READ: case GL_STREAM_COPY:
		case GL_STATIC_DRAW: case GL_STATIC_READ: case GL_STATIC_COPY:
		case GL_DYNAMIC_DRAW: case GL_DYNAMIC_READ: case GL_DYNAMIC_COPY:
			break;
		default:
			GLFlagError(context, 1, GL_INVALID_ENUM);
			return;
	}
	name = (target == GL_ARRAY_BUFFER) ? context->ArrayBufferBinding
	                                   : context->ElementArrayBufferBinding;
	b = vbo_Get(context, name);
	if (!b)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	if (b->mapped)
	{
		/* GL unmaps a mapped buffer whose store is replaced. */
		b->mapped = GL_FALSE;
	}

	/* A store that fits is reused in place, so the slots reading it keep
	 * their addresses; a larger one is a new block. */
	if ((GLsizeiptr)b->capacity < size || !b->data)
	{
		GLubyte *nd = malloc(size ? size : 1);

		if (!nd)
		{
			GLFlagError(context, 1, GL_OUT_OF_MEMORY);
			return;
		}
		if (b->data)
			free(b->data);
		b->data = nd;
		b->capacity = size ? size : 1;
	}
	if (data && size)
		memcpy(b->data, data, size);
	b->size = size;
	b->usage = usage;
	b->version++;
	vbo_Rebase(context, name, GL_FALSE);
}

void GLBufferSubData(GLcontext context, GLenum target, GLintptr offset, GLsizeiptr size, const GLvoid *data)
{
	MGLBufferObject *b;

	if (!vbo_TargetOk(target))
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	b = vbo_Bound(context, target);
	if (!b)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	if (offset < 0 || size < 0 || offset + size > b->size)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (b->mapped)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	if (data && size)
		memcpy(b->data + offset, data, size);
	b->version++;
	g_mglv3d_lock_epoch++;
}

void GLGetBufferParameteriv(GLcontext context, GLenum target, GLenum pname, GLint *params)
{
	MGLBufferObject *b;

	if (!vbo_TargetOk(target))
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	b = vbo_Bound(context, target);
	if (!b)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	if (!params)
		return;
	switch (pname)
	{
		case GL_BUFFER_SIZE:   *params = (GLint)b->size; break;
		case GL_BUFFER_USAGE:  *params = (GLint)b->usage; break;
		case GL_BUFFER_ACCESS: *params = (GLint)(b->access ? b->access : GL_READ_WRITE); break;
		case GL_BUFFER_MAPPED: *params = b->mapped ? GL_TRUE : GL_FALSE; break;
		default:
			GLFlagError(context, 1, GL_INVALID_ENUM);
	}
}

/* The store is CPU memory, so mapping hands it out directly. */
GLvoid *GLMapBuffer(GLcontext context, GLenum target, GLenum access)
{
	MGLBufferObject *b;

	if (!vbo_TargetOk(target) ||
	    (access != GL_READ_ONLY && access != GL_WRITE_ONLY && access != GL_READ_WRITE))
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return NULL;
	}
	b = vbo_Bound(context, target);
	if (!b || b->mapped || !b->data)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return NULL;
	}
	b->mapped = GL_TRUE;
	b->access = access;
	return b->data;
}

GLboolean GLUnmapBuffer(GLcontext context, GLenum target)
{
	MGLBufferObject *b;

	if (!vbo_TargetOk(target))
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return GL_FALSE;
	}
	b = vbo_Bound(context, target);
	if (!b || !b->mapped)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return GL_FALSE;
	}
	b->mapped = GL_FALSE;
	if (b->access != GL_READ_ONLY)
	{
		b->version++;
		g_mglv3d_lock_epoch++;
	}
	return GL_TRUE;
}

/* MGLDeleteContext: every buffer's store and the table. */
void vbo_FreeAll(GLcontext context)
{
	GLuint i;

	/* The context is being torn down: nothing more is drawn, and
	 * MGLDeleteContext has let the GPU finish. */
	for (i = 0; i < context->BufferSlots; i++)
	{
		if (!context->BufferObjects[i].used)
			continue;
		vbo_GpuRelease(context, &context->BufferObjects[i], GL_TRUE);
		if (context->BufferObjects[i].data)
			free(context->BufferObjects[i].data);
	}
	if (context->BufferObjects)
		free(context->BufferObjects);
	context->BufferObjects = NULL;
	context->BufferSlots = 0;
	context->ArrayBufferBinding = 0;
	context->ElementArrayBufferBinding = 0;
}
