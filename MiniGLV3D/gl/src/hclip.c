/*
 * (C) 1999 by Hyperion
 * All rights reserved
 *
 * This file is part of the MiniGL library project
 * See the file Licence.txt for more details
 *
 */

/*
 * Modified by Dennis van der Boon for use on the PiStorm with Pi4.
 * Copyright 2025-2026.
 */


#include "sysinc.h"

void GLFrontFace(GLcontext context, GLenum mode)
{
	if (mode == GL_CW || mode == GL_CCW)
	{
	   context->CurrentFrontFace = mode;
	}
	else
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
	}
}

void GLCullFace(GLcontext context, GLenum mode)
{
	if (mode == GL_FRONT || mode == GL_FRONT_AND_BACK || mode == GL_BACK)
	{
	context->CurrentCullFace = mode;
	}
	else
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
	}
}
