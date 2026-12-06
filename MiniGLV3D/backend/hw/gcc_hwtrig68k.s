/* GCC-BUILD ONLY -- do not assemble/link this into a vbcc build.
 * (C) 2025-2026 Dennis van der Boon
 *
 * vbcc already treats cos/sin/tan/atan/log/asin/floor/ceil (and sqrt,
 * atan2, pow -- those three are unaffected, see below) as compiler
 * intrinsics, inlining a real 68881 hardware instruction (or a short
 * hardware sequence for floor/ceil) directly at the call site, no library
 * call at all. GCC has no equivalent intrinsic for any of these names on
 * this target EXCEPT sqrt (which GCC already inlines to fsqrt.x by
 * default, needs no fix); without this file every other one goes through
 * -lm's full software implementation instead of the one real hardware
 * operation vbcc uses. atan2/pow have no direct 68881 instruction on
 * EITHER compiler -- both already agree those stay real calls, nothing
 * to fix there. This hand-written file closes the gap for the rest.
 *
 * Return convention: double in d0:d1, not fp0. That is clib2/GCC's real
 * ABI for a compiled double-returning function on this target, not vbcc's
 * own fp0-direct convention, and it is what clib2's own libm881.a math_*.o
 * files use. log/asin deliberately skip libm881's extra domain-check
 * branch -- see their own comment below.
 *
 * Assemble with: m68k-amigaos-as -m68020 -m68881 gcc_hwtrig68k.s */
	.text
	.globl _cos
_cos:
	fmove.d (4,sp),fp0
	fcos.x fp0,fp1
	fmove.d fp1,-(sp)
	move.l (sp)+,d0
	move.l (sp)+,d1
	rts

	.globl _sin
_sin:
	fmove.d (4,sp),fp0
	fsin.x fp0,fp1
	fmove.d fp1,-(sp)
	move.l (sp)+,d0
	move.l (sp)+,d1
	rts

	.globl _tan
_tan:
	fmove.d (4,sp),fp0
	ftan.x fp0,fp1
	fmove.d fp1,-(sp)
	move.l (sp)+,d0
	move.l (sp)+,d1
	rts

	.globl _atan
_atan:
	fmove.d (4,sp),fp0
	fatan.x fp0,fp1
	fmove.d fp1,-(sp)
	move.l (sp)+,d0
	move.l (sp)+,d1
	rts

/* log/asin: matches vbcc's own intrinsic exactly (one hardware instruction,
 * no domain/edge-case pre-check) -- libm881.a's own math_log.o/math_asin.o
 * add a branch for out-of-domain input (x<=0 for log, |x|>1 for asin), but
 * that branch's target is an unresolved external relocation in the
 * unlinked .o (ambiguous to reverse-engineer correctly standalone).
 * Skipping it matches vbcc's already-established behavior exactly rather
 * than guessing at it -- not a new correctness gap, just parity. */
	.globl _log
_log:
	fmove.d (4,sp),fp0
	flogn.x fp0,fp0
	fmove.d fp0,-(sp)
	move.l (sp)+,d0
	move.l (sp)+,d1
	rts

	.globl _asin
_asin:
	fmove.d (4,sp),fp0
	fasin.x fp0,fp0
	fmove.d fp0,-(sp)
	move.l (sp)+,d0
	move.l (sp)+,d1
	rts

/* floor/ceil: temporarily switch the FPU's own rounding mode (fpcr bits
 * 4-5) to round-toward-negative-infinity (floor) or round-toward-positive-
 * infinity (ceil), do one fint.x using that mode, then restore the
 * original fpcr -- correct by construction for every input (relies on
 * the hardware's own rounding logic, not a fintrz+compare+correction
 * sequence). Sequence copied from libm881.a's own math_floor.o/
 * math_ceil.o. floor needs an explicit clear-then-set (target mode 10
 * isn't all-1-bits); ceil's target mode (11) is all-1-bits, so a plain
 * OR onto the existing fpcr is sufficient without an explicit clear. */
	.globl _floor
_floor:
	move.l d2,-(sp)
	fmove.l fpcr,d1
	moveq #-49,d0
	and.l d1,d0
	moveq #32,d2
	or.l d2,d0
	fmove.l d0,fpcr
	fmove.d (8,sp),fp0
	fint.x fp0,fp0
	fmove.l d1,fpcr
	fmove.d fp0,-(sp)
	move.l (sp)+,d0
	move.l (sp)+,d1
	move.l (sp)+,d2
	rts

	.globl _ceil
_ceil:
	fmove.l fpcr,d0
	moveq #48,d1
	or.l d0,d1
	fmove.l d1,fpcr
	fmove.d (4,sp),fp0
	fint.x fp0,fp0
	fmove.l d0,fpcr
	fmove.d fp0,-(sp)
	move.l (sp)+,d0
	move.l (sp)+,d1
	rts
