/*
 * (C) 2025-2026 Dennis van der Boon
 */

#ifndef V3D_FRAME_H
#define V3D_FRAME_H

#include "v3d_types.h"
#include "v3d_device.h"

/*
 * MiniGLV3D -- persistent per-context GPU memory pools + binner
 * out-of-memory (OOM) spill handling.
 *
 * Pool sizes: the zbuffer's bytes-per-pixel factor follows zbuffer_bits
 * (see v3d_frame_compute_pool_sizes), and tile_alloc is exactly
 * tilesX*tilesY*64, align(4096), +8192, +512*1024 (8192 = the PTB's first
 * two automatic chunk allocations, so OOM isn't hit immediately even with
 * zero real geometry; 512*1024 = perf margin, not correctness). Robustness
 * beyond that initial size comes from the OOM-interrupt spill mechanism
 * below, not from over-provisioning upfront.
 *
 * OOM handling: V3D_CTL_INT_STS bit V3D_INT_OUTOMEM (v3d_regs.h) signals
 * the binner ran out of tile allocation memory mid-frame. Response:
 * allocate a new block, write its address/size to V3D_BPOA/V3D_BPOS, and
 * the binner resumes automatically -- this can chain (if the spill itself
 * overflows, the same interrupt fires again). There is no GMP (GPU Memory
 * Protection, a V3D-internal feature) reload step: GMP_CFG's PROT_ENABLE
 * bit is never set anywhere in v3d_init/power_on_V3D, so GMP filtering
 * should be at its power-on-disabled default -- a documented assumption,
 * not a certainty.
 */

#define V3D_SPILL_BLOCK_SIZE (256 * 1024)  /* bytes per spill block */
#define V3D_MAX_SPILL_BLOCKS 8               /* the size of V3DFrame's free-block pool; a binning job takes as many spill blocks as it asks for */

/* spill_blocks/spill_count hold the POOL of FREE spill blocks kept for reuse.
 * The blocks in use are on the retire list in v3d_frame.c until the GPU is
 * done with them. */
typedef struct V3DFrame {
    v3d_u32 tilesX, tilesY;

    v3d_mem spill_blocks[V3D_MAX_SPILL_BLOCKS];
    int spill_count;

    /* This context's own job count: jobs_submitted = jobs whose render was
     * submitted, so the job being built is jobs_submitted + 1; the retire
     * list's entries carry the frame they belong to and that number
     * (v3d_frame.c). Per context, because a render wait proves only the
     * waiting context's own jobs done. Start at 0 (the context is allocated
     * cleared). */
    v3d_u32 jobs_submitted;
    int     job_spills;
    /* This context counts among the sacrificial block's holders
     * (v3d_frame_hold_sacrifice). */
    int     holds_sacrifice;
} V3DFrame;

/* Event counters, monotonic, never reset. For diagnostics and hardware tests. */
extern v3d_u32 g_mglv3d_bin_spills;      /* spill blocks handed to the binner */
extern v3d_u32 g_mglv3d_bin_spill_fails; /* refusals: the job ends on the sacrificial block, dropped */
extern v3d_u32 g_mglv3d_state_buf_grows; /* v3d_cl_claim_grow reallocations */
extern v3d_u32 g_mglv3d_frames_dropped;  /* drop exits: gl_FramePresent, gl_FramePresentFBO, render lock */
extern v3d_u32 g_mglv3d_retire_leaks;    /* blocks leaked because the retire list could not grow */

/* Requested Z-BUFFER precision in bits -- 32 (D32F, the default) or 16 (D16).
 *
 * NOTE this is Z-buffer depth, NOT screen depth. "Depth" is overloaded on
 * AmigaOS, where SA_Depth/CYBRMATTR_DEPTH mean the screen's bits-per-pixel.
 * The public setter, mglChooseZBufferDepth, has "ZBuffer" in its name for
 * the same reason.
 *
 * Read once by v3d_context_init and copied into V3DContext::zbuffer_bits;
 * everything after that reads the context field, never this. It has to be a
 * pre-context global because the zbuffer is ALLOCATED during context init, so
 * the format must be known before a context exists -- the same reason GLUT's
 * glutInitDisplayMode/glutInitDisplayString must precede glutCreateWindow.
 *
 * D16 is offered because callers may want the memory, but it is a precision
 * downgrade (see v3d_frame_compute_pool_sizes). D32F is the default. */
extern int g_v3d_requested_zbuffer_bits;

/* Computes zbuffer/tile_state/tile_alloc sizes and tile counts for a width x
 * height draw region. zbuffer_bits selects the Z format (16 or 32). */
void v3d_frame_compute_pool_sizes(v3d_u16 width, v3d_u16 height,
                                   int zbuffer_bits,
                                   v3d_u32* zbuffer_size,
                                   v3d_u32* tile_state_size,
                                   v3d_u32* tile_alloc_size,
                                   v3d_u32* tilesX,
                                   v3d_u32* tilesY);

/* Spill blocks, replaced state_buf blocks and the code of generated programs
 * drawext.c's cache evicts go on a retire list, tagged with the sequence
 * number of the job that uses them; v3d_frame_retire releases them after a
 * SUCCESSFUL render wait for that job -- the rule and place of texture
 * renaming's parked memory (MGLFlushPendingRender, context.c). Spill blocks
 * go back to the frame's pool for the next job; the others are freed. */

/* Records tilesX/tilesY and empties the spill pool. Called from
 * v3d_context_init and v3d_context_resize. Does NOT touch the persistent
 * pools -- those live in V3DContext and are sized/allocated once at
 * context-create/resize. */
void v3d_frame_begin(V3DFrame* frame, v3d_u32 tilesX, v3d_u32 tilesY);

/* Frees this frame's blocks on the retire list (other contexts' entries
 * stay) and every block in its spill pool, whatever the GPU state (teardown
 * frees the pools they point into anyway; a resize has waited for every
 * render). Idempotent. Called from v3d_context_free and v3d_context_resize. */
void v3d_frame_end(V3DDevice* device, V3DFrame* frame);

/* Start of a binning job: resets the per-job spill count. */
void v3d_frame_binning_job_begin(V3DFrame* frame);

/* A render job was just submitted: blocks tagged so far belong to it. */
void v3d_frame_render_submitted(V3DFrame* frame);

/* After a SUCCESSFUL render wait: release every block of the waited-for job
 * or earlier. Never call it after a failed wait -- the job may still run. */
void v3d_frame_retire(V3DDevice* device, V3DFrame* frame);

/*
 * Hands out one spill block for the binner (from the pool, or newly
 * allocated: 4096-aligned like tile_alloc, and cache-flushed once) and puts
 * it on the retire list. Returns NULL when an allocation fails or a new
 * block would leave less free memory than the reserve (V3D_SPILL_RESERVE,
 * v3d_frame.c); the caller then finishes the job on
 * v3d_frame_sacrificial_block and drops the frame (v3d_wait_binning_timeout,
 * v3d_submit_timeout.c). The returned pointer points into the retire list
 * and is valid until the list next changes.
 */
v3d_mem* v3d_frame_add_spill_block(V3DDevice* device, V3DFrame* frame);

/*
 * When v3d_frame_add_spill_block refuses: one block, shared by every context,
 * allocated when the first context is created and kept until the last one
 * goes (v3d_frame_hold_sacrifice / v3d_frame_release_sacrifice), that the
 * binner may be handed again and again so the job runs to its end. Its tile
 * lists are garbage, so the job's render must never run -- the caller drops
 * the frame. Without it a refused binner waits for memory for good, and every
 * later job times out until the Pi is power-cycled. Without one, the refusing
 * job's own last spill block (`frame`'s, never another context's: that one
 * may still be read by its render); NULL only if neither exists and the
 * allocation fails. `frame` NULL: only the shared block, allocated if missing.
 */
v3d_mem* v3d_frame_sacrificial_block(V3DDevice* device, V3DFrame* frame);

/* A context takes its place among the sacrificial block's holders (at
 * creation; the block is allocated if it is missing), and gives it up (at
 * teardown; the last one frees the block). Each frame counts once. */
void v3d_frame_hold_sacrifice(V3DDevice* device, V3DFrame* frame);
void v3d_frame_release_sacrifice(V3DDevice* device, V3DFrame* frame);

/*
 * A refused job whose binning has finished and which is dropped, never
 * rendered: its spill blocks go back to the pool (or are freed) at once.
 */
void v3d_frame_job_dropped(V3DDevice* device, V3DFrame* frame);

/*
 * Retires an already-allocated block (state_buf's old backing memory after
 * v3d_cl_claim_grow reallocates it, or an evicted generated program's code,
 * drawext.c) instead of freeing it immediately: an EARLIER draw call in the
 * frame being built may already have baked an
 * address inside it into a CL packet, and the GPU does not read that packet
 * until the frame is submitted, so the block must stay valid until that
 * job's render has completed. If the retire list cannot grow the block is
 * leaked (counted in g_mglv3d_retire_leaks), never freed early.
 */
void v3d_frame_defer_free(V3DFrame* frame, v3d_mem* mem);

#endif /* V3D_FRAME_H */
