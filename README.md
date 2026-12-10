# PiStormV3D

**minigl.library 31.0**: OpenGL 1.1 for 68k AmigaOS, drawn by the Broadcom
V3D 4.2 GPU of a Raspberry Pi 4 acting as the graphics back end for a 68k Amiga
over PiStorm.

The driver is MiniGLV3D. It keeps MiniGL's API and ships as one shared
library, `minigl.library`, which a program opens at run time.

## What it does

The library carries four families of entry point behind a single dispatch
table. There is no separate `glu.library` or `glut.library`.

| Family | What is there |
|---|---|
| **MGL** | MiniGL's own calls: context creation, the display, the main loop, and the `mglChoose*` calls that size buffers before a context exists. |
| **GL** | OpenGL 1.1, as far as it goes. `glGetString(GL_VERSION)` reports 1.1 as the shape of the API, not as a conformance claim. |
| **GLU** | Part of GLU: the two matrix helpers, the mipmap builder, the error strings and the quadrics. |
| **GLUT** | Enough GLUT for a single-window or fullscreen program: the lifecycle, four callbacks, game mode and the five solids. |

Beyond GL 1.1, `glGetString(GL_EXTENSIONS)` names these: `GL_MGL_ARB_multitexture`,
`GL_EXT_compiled_vertex_array`, `GL_MGL_packed_pixels`, `GL_EXT_color_table`,
`GL_EXT_paletted_texture`, `GL_EXT_shared_texture_palette`,
`GL_ARB_vertex_buffer_object`, `GL_EXT_framebuffer_object`,
`GL_EXT_texture_env_add`, `GL_SGIS_texture_edge_clamp`,
`GL_EXT_texture_edge_clamp`, `GL_EXT_bgra`, `GL_EXT_rescale_normal`,
`GL_SGIS_texture_lod`, `GL_EXT_separate_specular_color`,
`GL_ARB_texture_border_clamp`, `GL_EXT_texture_filter_anisotropic`,
`GL_ARB_texture_env_combine`, `GL_ARB_texture_env_dot3`,
`GL_ARB_texture_env_crossbar`, `GL_ARB_texture_cube_map`,
`GL_EXT_texture_cube_map`, `GL_ARB_texture_compression`,
`GL_EXT_texture_compression_s3tc` and `GL_EXT_texture3D`. Among them:

- **Buffer objects**, `GL_ARB_vertex_buffer_object`: `glGenBuffers`,
  `glDeleteBuffers`, `glIsBuffer`, `glBindBuffer`, `glBufferData`,
  `glBufferSubData`, `glGetBufferParameteriv`, `glMapBuffer` and
  `glUnmapBuffer`, each also under its ARB name. The store is CPU memory.
- **Framebuffer objects**, `GL_EXT_framebuffer_object`: seventeen entry points
  under their EXT names, `glGenerateMipmapEXT` among them. A program can render
  into a texture, with a depth renderbuffer if it wants one, or into a colour
  renderbuffer.
- **Compressed textures**, `GL_ARB_texture_compression` and
  `GL_EXT_texture_compression_s3tc`: the four S3TC formats are kept as the
  GPU's own BC1, BC2 and BC3 blocks.
- **3D textures**, `GL_EXT_texture3D`: `glTexImage3D` and `glTexSubImage3D`,
  drawn as a cube map is.

Of GL 1.1 itself, the six user clip planes (`glClipPlane`), the logic op
(`glLogicOp`) and the polygon stipple (`glPolygonStipple`) are drawn on the
GPU, by shaders generated for the draw. The logic op is not applied to
`glBitmap` and `glDrawPixels`.

Display lists record `glBegin`/`glEnd` geometry and, outside a block,
`glColor`, `glNormal3f`, `glBindTexture`, `glCallList`, `glRasterPos`,
`glPixelZoom`, `glBitmap`, `glDrawPixels` and `glPolygonStipple`. Every other
call made while a list is compiled runs at once and is not replayed.

### What it does not have

- the accumulation buffer and the stencil buffer: their calls keep GL's state
  for `glGet`, the stencil test passes and `glAccum` records
  `GL_INVALID_OPERATION`
- line stipple and the attribute stacks
- 1D textures, and the texture queries other than `glGetTexParameter*`:
  `glGetTexImage`, `glGetTexLevelParameter*`, `glGetTexGen*`, `glGetTexEnv*`
- evaluators and NURBS, selection and feedback
- `glCopyPixels`, `glPixelTransfer` and `glPixelMap`
- `GL_NORMALIZE` and `GL_RESCALE_NORMAL`: both are accepted and have no effect

## Using it from a program

```c
#include <proto/minigl.h>
```

`proto/minigl.h` pulls in everything else. Call `MiniGLOpen()` before any
`gl*` call and `MiniGLClose()` at the end, and link the import library,
`lib/libminigl_dispatch.a` (built below).

A program built with these headers needs a minigl.library 31.0 with the
275-slot table: MiniGLOpen refuses one with fewer (earlier 31.0 libraries had
231, 232, 251 or 270). The dispatch table has 275 slots and the dispatch ABI is 5.
The first 215 slots match the Amiberry MiniGL 30.4 SDK, including
`glTexParameterf`; 216-232 are the framebuffer-object calls, 233-236
`glTexParameterfv`/`iv` and `glGetTexParameterfv`/`iv`, 237-251 the
GL_ARB_vertex_blend and GL_ARB_matrix_palette calls, 252-262 `glStencilFunc`,
`glStencilOp`, `glStencilMask`, `glClearStencil`, `glAccum`, `glClearAccum`,
`glDrawRangeElements`, `glColorSubTable` and the three colour-table queries,
263-270 `glRasterPos4f` (every `glRasterPos` form goes through it),
`glDrawPixels`, `glBitmap`, `glPixelZoom`, `glCompressedTexImage2D`,
`glCompressedTexSubImage2D`, `glTexImage3D` and `glTexSubImage3D`, 271-272
`glClipPlane` and `glGetClipPlane`, 273 `glLogicOp`, and 274-275
`glPolygonStipple` and `glGetPolygonStipple`.
On PiStorm, `glTexParameterf` accepts the same parameters as
`glTexParameteri` (filters, wraps, the base/max level, the min/max LOD, the
anisotropy), as whole numbers; `glTexParameterfv`/`iv` also take
`GL_TEXTURE_BORDER_COLOR`. A program built with an older 31.x header sends
`glTexParameterfv`'s first value only, as slot 215, so it cannot set the
border colour. Programs built with the 29.x or 30.0 SDK still run on 31.0.

The other way in is to link the driver archive, `libminiglv3d.a`, statically.
Then `MiniGLOpen()` is not used and `MGLInit()` is the first call.

## Requirements

- A 68k Amiga with a PiStorm on a Raspberry Pi 4. The driver reaches the GPU
  through `devicetree.resource` and its registers directly.
- `cybergraphics.library`: the driver renders into a cybergraphics bitmap.
- A stack of 128000 bytes for the program; `MGLInit()` warns below that.

## Building

With the m68k-amigaos-gcc toolchain (built here with GCC 6.5.0b and binutils
2.46):

```sh
make -C MiniGLV3D
cp MiniGLV3D/libminiglv3d.a minigl-shared-library/third_party/pistorm3d/
cd minigl-shared-library
make -f Makefile_dispatch.gcc PISTORM3D_LIB=third_party/pistorm3d/libminiglv3d.a \
     PISTORM3D_EXTRA=<clib2>/lib/libm020/libm881.a
make -f Makefile_dispatch.gcc importlib
```

The first command builds the driver archive, the fourth `minigl.library` (in
`bin/dispatch-pistorm3d-gcc/`) and the last the import library. The header of
`MiniGLV3D/Makefile` says which compiler flags are required rather than chosen,
and why; `-fno-strict-aliasing` in particular is not optional.

## Layout

| Path | Contents |
|---|---|
| `MiniGLV3D/gl/` | the GL, GLU and GLUT layer and its headers |
| `MiniGLV3D/backend/` | the V3D back end: command lists, the shader assembler, textures, memory, job submission |
| `MiniGLV3D/Makefile` | builds the driver archive, `libminiglv3d.a` |
| `MiniGLV3D/doc/` | the AutoDoc: `mgl.doc`, every entry point, and `mgl_changes.doc`, its revision history |
| `minigl-shared-library/` | the shared library around the driver: the library and its dispatch table (`library/`), the client headers (`include/`), the import library's sources (`client/`) and copies of the driver's headers (`third_party/pistorm3d/`) |
| `backend/include/` | a copy of `MiniGLV3D/backend/include`, which the client header `mgl/vertexbuffer.h` reaches as `../../../backend/include` |

## Credits and licence

- **MiniGL**: Hyperion, (C) 1999. The MiniGL-derived sources are under the
  Hyperion MiniGL Open Source License, `MiniGLV3D/Licence.txt`, whose condition
  2 asks for modifications to be made available to the Amiga developer
  community. Surgeon and Olivier Fabre are credited in the sources for their
  work on it.
- **The V3D port**, its back end and framebuffer objects: Dennis van der Boon,
  (C) 2025-2026.
- **The V3D assembler and hardware headers**: Macoy Madson, MIT licence, with
  code from Mesa (Broadcom 2016 and 2017, VMware 2008).
- **Buffer objects**, lit vertex arrays with a normal per vertex, buffer copies
  recycled through the texture pool, display lists drawn from a GPU copy, and
  the submit task stopping with its context: patches by ladislawv.
  `gl/src/buffer.c` is MIT for its own code.
- **minigl-shared-library**: started by SteffenHaeuser in his PiStorm-3D_CM4
  project, and developed further with the driver.
