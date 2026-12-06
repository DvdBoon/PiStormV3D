/*
 * (C) 2025-2026 Dennis van der Boon
 *
 * `strtod` compatibility shim -- same root cause and same pattern as
 * compat_stricmp.c. This toolchain's `atof()`, used directly by bounce.c
 * (the unmodified original MiniGL/demos source) for its -xmin/-xmax/-rot
 * command-line float arguments, resolves internally to `strtod`, which
 * this toolchain's runtime library does not itself provide.
 *
 * A single, shared, real implementation here (compiled into every demo
 * build the same way compat_stricmp.o already is) lets bounce.c's own
 * source stay byte-for-byte unmodified. Handles the decimal-float
 * subset real command-line float arguments actually need (optional
 * leading whitespace, optional sign, integer/fraction digits, optional
 * e/E exponent) -- not hex-float or NaN/Inf parsing, which nothing in
 * this project's demo set needs.
 *
 * Only `strtod` is provided here, deliberately. `atof` itself resolves
 * fine against this toolchain's own runtime library; it just calls
 * `strtod` internally, which the library does NOT provide. Defining our
 * own `atof` here as well would collide with the library's real one.
 */

double strtod(const char *s, char **endptr)
{
	const char *p = s;
	double result = 0.0;
	double sign = 1.0;
	double frac_scale;
	int exponent = 0;
	int exp_sign = 1;
	int any_digits = 0;

	while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')
		p++;

	if (*p == '+' || *p == '-')
	{
		if (*p == '-')
			sign = -1.0;
		p++;
	}

	while (*p >= '0' && *p <= '9')
	{
		result = result * 10.0 + (double)(*p - '0');
		any_digits = 1;
		p++;
	}

	if (*p == '.')
	{
		p++;
		frac_scale = 0.1;
		while (*p >= '0' && *p <= '9')
		{
			result += (double)(*p - '0') * frac_scale;
			frac_scale *= 0.1;
			any_digits = 1;
			p++;
		}
	}

	if (!any_digits)
	{
		if (endptr)
			*endptr = (char *)s;
		return 0.0;
	}

	if (*p == 'e' || *p == 'E')
	{
		const char *exp_start = p;
		p++;
		if (*p == '+' || *p == '-')
		{
			if (*p == '-')
				exp_sign = -1;
			p++;
		}
		if (*p >= '0' && *p <= '9')
		{
			while (*p >= '0' && *p <= '9')
			{
				exponent = exponent * 10 + (*p - '0');
				p++;
			}
		}
		else
		{
			p = exp_start; /* no digits after e/E -- not part of the number */
		}
	}

	if (exponent != 0)
	{
		double scale = 1.0;
		int i;
		for (i = 0; i < exponent; i++)
			scale *= 10.0;
		if (exp_sign > 0)
			result *= scale;
		else
			result /= scale;
	}

	if (endptr)
		*endptr = (char *)p;

	return sign * result;
}
