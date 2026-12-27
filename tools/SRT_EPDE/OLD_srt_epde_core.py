R = 3

from sympy import S, Symbol, binomial, factorial, cancel
from sympy.tensor.tensor import TensorHead, TensorIndex, TensorIndexType, TensorSymmetry
from sympy import Add, Mul, sympify
from sympy.tensor.tensor import Tensor, TensAdd, TensMul, TensExpr
from sympy.tensor.tensor import canon_bp
import evaluate_feq_sum as equilibrium_moments

space = TensorIndexType("Space", dim=3, metric_symmetry=1)
c = TensorHead("c", [space])

# ---------------------------------------------------------------------------
# 1. Define derivative markers, epsilon, and the LHSCoefficients of the f expansion.
# ---------------------------------------------------------------------------
epsilon = Symbol("epsilon")
Delta_x_0 = Symbol("Delta_x_0")
Delta_t_0 = Symbol("Delta_t_0")
Dt = Symbol("D_t")
Dx = TensorHead("D_x", [space])
tau = Symbol("tau")

# Coordinates and derivative markers use physical units.
# The fixed reference scales enter the Taylor operator and carry through all steps.
# tau and the macroscopic fields use lattice units; the LaTeX printer adds stars.
# Derivative markers act on the whole product of fields in each term.

# f[p] represents f^(p)(x, t).
# We do not represent the i index in sympy. We then handle the sums over i manually.
# Its coordinate dependence is implicit; derivatives remain unevaluated.
f = []
feq = []
rho_part = []
rho_u_part = []
rho_uu_part = []

# Full macroscopic quantities, used after summing the expansion orders.
rho = Symbol("rho")
rho_u = TensorHead("rho_u", [space])
rho_uu = TensorHead("rho_uu", [space, space],
	TensorSymmetry.fully_symmetric(2))

# LHSCoefficients[p] will contain everything multiplying epsilon**p.
LHSCoefficients = []

for p in range(R + 1):
	f.append(Symbol("f_" + str(p)))
	feq.append(Symbol("feq_" + str(p)))
	rho_part.append(Symbol("rho_" + str(p)))
	rho_u_part.append(TensorHead("rho_u_" + str(p), [space]))
	# rho_uu_part[p](j, k) represents the whole coefficient (rho u_j u_k)^(p).
	rho_uu_part.append(TensorHead("rho_uu_" + str(p), [space, space],
		TensorSymmetry.fully_symmetric(2)))
	LHSCoefficients.append(S.Zero)

# ---------------------------------------------------------------------------
# 2. Expand each power r of the Taylor operator.
# ---------------------------------------------------------------------------
for r in range(R + 1):
	# Choose the number of time derivatives in this operator term.
	for time_count in range(r + 1):
		space_count = r - time_count

		# A time derivative contributes epsilon**2.
		# A spatial derivative contributes epsilon.
		operator_order = 2 * time_count + space_count
		if operator_order > R:
			continue

		# Binomial coefficient from expanding the bracket,
		# divided by the factorial from the Taylor expansion.
		factor = binomial(r, time_count) / factorial(r)
		# One reference timestep per time derivative, one spacing per spatial derivative.
		factor = factor * Delta_t_0**time_count * Delta_x_0**space_count

		# Build the product of derivative markers.
		derivative_product = Dt ** time_count

		# Each spatial derivative also introduces one velocity factor.
		velocity_product = S.One
		for number in range(space_count):
			j = TensorIndex("j" + str(number), space)
			derivative_product = derivative_product * Dx(-j)
			velocity_product = velocity_product * c(j)

		# Apply this operator term to every coefficient of f.
		for p in range(R + 1):
			total_order = p + operator_order
			if total_order > R:
				continue
			term = factor * velocity_product * derivative_product * f[p]
			LHSCoefficients[total_order] = (LHSCoefficients[total_order] + term)

for r in range(R+1):
	print("Full left side, r =", r, ":")
	print(LHSCoefficients[r])
	print()
	
# STEP 2: Find lower order substitutions
lowerOrderSubstitutions = LHSCoefficients.copy()
for r in range(R+1):
	# subtract f which is the same on both sides
	lowerOrderSubstitutions[r] = lowerOrderSubstitutions[r] - f[r]
	lowerOrderSubstitutions[r] = - tau * lowerOrderSubstitutions[r] 
	lowerOrderSubstitutions[r] = lowerOrderSubstitutions[r] + feq[r]
	
for r in range(R+1):
	print("Lower order substitution, r =", r, ":")
	print(lowerOrderSubstitutions[r])
	print()
	
# STEP 3: Form continuity equations
continuityEquations = LHSCoefficients.copy()
for r in range(R+1):
	# subtract f which is the same on both sides
	continuityEquations[r] = continuityEquations[r] - f[r]
	# we just imagine summing it over i here, no need to do it in sympy

for r in range(R+1):
	print("Continuity equation, r =", r, ":")
	print(continuityEquations[r])
	print()
	
# STEP 4: Form momentum equations
momentumEquations = LHSCoefficients.copy()
q = TensorIndex("q", space)
for r in range(R+1):
	# subtract f which is the same on both sides
	momentumEquations[r] = momentumEquations[r] - f[r]
	momentumEquations[r] = momentumEquations[r] * c(q)
	# we just imagine summing it over i here, no need to do it in sympy

for r in range(R+1):
	print("Momentum equation, r =", r, ":")
	print(momentumEquations[r])
	print()
	
# STEP 5: Process continuity and momentum equations
def processEquation(equation):
	numberOfChanges = 0
	# Expand brackets, then obtain the individual terms.
	equation = sympify(equation).expand()
	
	if isinstance(equation, (Add, TensAdd)):
		terms = equation.args
	else:
		terms = [equation]

	# SymPy may combine distributions into a shared scalar coefficient.
	# Split that coefficient so each distribution is processed separately.
	expanded_terms = []
	for term in terms:
		if isinstance(term, TensMul) and isinstance(term.coeff, Add):
			for coefficient in term.coeff.args:
				expanded_terms.append(coefficient * term.nocoeff)
		else:
			expanded_terms.append(term)
	terms = expanded_terms
		
	result = S.Zero
	
	for term in terms:
		# Obtain the factors multiplied together in this term.
		if isinstance(term, (Mul, TensMul)):
			factors = term.args
		else:
			factors = [term]

		prefactor = S.One
		velocity_indices = []
		f_and_feq_count = 0
		order = None

		for factor in factors:
			# Record each c factor and its spatial index.
			if isinstance(factor, Tensor) and factor.component == c:
				velocity_indices.append(factor.get_indices()[0])
				continue

			# Identify the distribution and its expansion order.
			if factor in f:
				order = f.index(factor)
			elif factor in feq:
				order = feq.index(factor)
			else:
				prefactor = prefactor * factor
				continue

			f_and_feq_count = f_and_feq_count + 1
		
		# If this term does not contain f or feq, leave it unchanged
		if f_and_feq_count != 1:
			result = result + term
			continue
		
		# If this term contains zero c factors, convert to density
		if len(velocity_indices) == 0:
			replacement = rho_part[order]
			
		# If this term contains one c factor, convert to momentum
		if len(velocity_indices) == 1:
			j = velocity_indices[0]
			replacement = rho_u_part[order](j)
		
		# If this term contains multiple c factors, substitute f.
		if len(velocity_indices) > 1:
			if f[order] in factors:
				replacement = term.subs(f[order], lowerOrderSubstitutions[order])
				replacement = replacement.expand()
				result = result + replacement
				numberOfChanges = numberOfChanges + 1
			else:
				# feq terms will be treated in a different pass
				result = result + term

			continue

		# The original derivative markers remain in prefactor.
		numberOfChanges = numberOfChanges + 1
		result = result + prefactor * replacement
	
	result = canon_bp(result) # this combines equivalent tensor expressions
	return result, numberOfChanges
	

# Convert a full equilibrium moment to its coefficient of epsilon^order.
# Keep rho*u and rho*u*u together, without expanding their coefficients.
def equilibrium_coefficient(expression, order):
	expression = sympify(expression).expand()
	if isinstance(expression, (Add, TensAdd)):
		terms = expression.args
	else:
		terms = [expression]

	converted_terms = []
	for term in terms:
		if term == 0:
			continue
		if isinstance(term, (Mul, TensMul)):
			factors = term.args
		else:
			factors = [term]

		prefactor = S.One
		velocity_indices = []
		density_count = 0
		for factor in factors:
			if factor == equilibrium_moments.rho:
				density_count = density_count + 1
				continue
			if isinstance(factor, Tensor) and factor.component == equilibrium_moments.u:
				velocity_indices.append(factor.get_indices()[0])
				continue
			prefactor = prefactor * factor

		if density_count != 1:
			raise ValueError("Each equilibrium moment term must contain one density factor.")

		if len(velocity_indices) == 0:
			replacement = rho_part[order]
		elif len(velocity_indices) == 1:
			j = velocity_indices[0]
			replacement = rho_u_part[order](j)
		elif len(velocity_indices) == 2:
			j = velocity_indices[0]
			k = velocity_indices[1]
			replacement = rho_uu_part[order](j, k)
		else:
			raise ValueError("The quadratic equilibrium has at most two velocity factors.")

		# Delta tensors retain their original indices and contractions.
		converted_terms.append(prefactor * replacement)

	# Assemble the sum once, instead of rebuilding it for every term.
	return canon_bp(TensAdd(*converted_terms))


# Convert the remaining equilibrium moments into macroscopic quantities.
def convert_feq(equation):
	equation = sympify(equation).expand()
	if isinstance(equation, (Add, TensAdd)):
		terms = equation.args
	else:
		terms = [equation]

	# Separate equilibrium distributions collected into one scalar coefficient.
	expanded_terms = []
	for term in terms:
		if isinstance(term, TensMul) and isinstance(term.coeff, Add):
			for coefficient in term.coeff.args:
				expanded_terms.append(coefficient * term.nocoeff)
		else:
			expanded_terms.append(term)
	terms = expanded_terms

	converted_terms = []
	for term in terms:
		if isinstance(term, (Mul, TensMul)):
			factors = term.args
		else:
			factors = [term]

		prefactor = S.One
		velocity_indices = []
		feq_count = 0
		order = None
		for factor in factors:
			if isinstance(factor, Tensor) and factor.component == c:
				velocity_indices.append(factor.get_indices()[0])
				continue
			if factor in feq:
				order = feq.index(factor)
				feq_count = feq_count + 1
				continue
			prefactor = prefactor * factor

		# Already macroscopic terms pass through unchanged.
		if feq_count == 0:
			converted_terms.append(term)
			continue
		if feq_count != 1:
			raise ValueError("Each term must contain only one equilibrium distribution.")

		# Evaluate only the c factors and the full equilibrium distribution.
		integrand = equilibrium_moments.f_eq
		for index in velocity_indices:
			integrand = integrand * c(index)
		moment = equilibrium_moments.evaluate_feq_sum(integrand)

		# Use the order of feq, keeping macroscopic products unexpanded.
		replacement = equilibrium_coefficient(moment, order)
		# The original derivative markers and constants are in prefactor.
		converted_terms.append(prefactor * replacement)

	result = TensAdd(*converted_terms).expand()
	if isinstance(result, TensExpr):
		result = result.contract_metric(space.metric)
	return canon_bp(result)


continuityEquationsProcessed = continuityEquations.copy()
momentumEquationsProcessed = momentumEquations.copy()
for r in range(R+1):	
	numberOfChanges = 1
	while numberOfChanges > 0:
		equation, numberOfChanges = processEquation(continuityEquationsProcessed[r])
		continuityEquationsProcessed[r] = equation
	numberOfChanges = 1
	while numberOfChanges > 0:
		equation, numberOfChanges = processEquation(momentumEquationsProcessed[r])
		momentumEquationsProcessed[r] = equation

# All f substitutions are finished. Convert the remaining feq terms once.
for r in range(R+1):
	continuityEquationsProcessed[r] = convert_feq(continuityEquationsProcessed[r])
	momentumEquationsProcessed[r] = convert_feq(momentumEquationsProcessed[r])
	
for r in range(R+1):
	print("Processed continuity equation, r =", r, ":")
	print(continuityEquationsProcessed[r])
	print()

for r in range(R+1):
	print("Processed momentum equation, r =", r, ":")
	print(momentumEquationsProcessed[r])
	print()
	
# STEP 6: Sum the equations and restore full macroscopic quantities.
def sum_orders(equations):
    """Combine orders 0 through len(equations)-1 into full fields.

    The returned expression equals O(epsilon**len(equations)).
    Derivative markers and the products rho*u and rho*u*u stay intact.
    """
    maximum_order = len(equations) - 1
    if maximum_order < 0:
        raise ValueError("Provide the equations starting from order zero.")

    # Multiply each equation by its power of epsilon, then sum.
    weighted_equation = S.Zero
    for r in range(len(equations)):
        weighted_equation = weighted_equation + epsilon**r * equations[r]
    weighted_equation = canon_bp(weighted_equation.expand())

    if isinstance(weighted_equation, (Add, TensAdd)):
        terms = weighted_equation.args
    else:
        terms = [weighted_equation]

    # Each group holds one derivative expression and its expansion parts.
    # For example: epsilon**2 * Dt * (rho_part[0] + epsilon*rho_part[1]).
    groups = {}
    for term in terms:
        if term == 0:
            continue

        if isinstance(term, TensExpr):
            term = term.doit()
            scalar = term.coeff
            indices = term.get_indices()
            heads = term.components
        else:
            scalar = term
            indices = []
            heads = []

        # Replace a momentum or momentum-flux part by its full tensor.
        # Keep its order separately; preserve every index and contraction.
        tensor_factors = []
        tensor_order = None
        position = 0
        for head in heads:
            slots = indices[position:position + head.rank]
            position = position + head.rank

            if head in rho_u_part or head in rho_uu_part:
                if tensor_order is not None:
                    raise ValueError("Expected one macroscopic quantity per term.")
                if head in rho_u_part:
                    tensor_order = rho_u_part.index(head)
                    head = rho_u
                else:
                    tensor_order = rho_uu_part.index(head)
                    head = rho_uu
            else:
                name = str(head.name)
                is_delta = head == space.metric or (name.startswith("delta") and name[5:].isdigit())
                if head != Dx and not is_delta:
                    raise ValueError("Unexpected tensor in Step 6: " + name)

            tensor_factors.append(head(*slots))

        # SymPy can put several density parts or epsilon powers into one
        # scalar coefficient. Treat each of those terms separately.
        for scalar_term in Add.make_args(scalar.expand()):
            powers = scalar_term.as_powers_dict()
            total_order = int(powers.get(epsilon, 0))
            time_count = int(powers.get(Dt, 0))
            coefficient = scalar_term / (epsilon**total_order * Dt**time_count)
            part_order = tensor_order
            density_factor = S.One

            for order in range(len(rho_part)):
                if coefficient.has(rho_part[order]):
                    if part_order is not None or coefficient.as_powers_dict().get(rho_part[order]) != 1:
                        raise ValueError("Expected one macroscopic quantity per term.")
                    part_order = order
                    density_factor = rho
                    coefficient = coefficient / rho_part[order]

            if part_order is None:
                raise ValueError("No expansion part found in this term.")
            if not coefficient.free_symbols <= {tau, Delta_x_0, Delta_t_0}:
                raise ValueError("Expected a constant coefficient depending only on tau, Delta_x_0 and Delta_t_0.")

            # Remove the part's own epsilon power. The remaining power
            # multiplies the full quantity after recombination.
            outside_order = total_order - part_order
            if outside_order < 0 or total_order > maximum_order:
                raise ValueError("An expansion part has an inconsistent epsilon order.")

            full_term = TensMul(Dt**time_count, density_factor, *tensor_factors)
            full_term = canon_bp(full_term.expand())
            key = (outside_order, full_term)
            if key not in groups:
                groups[key] = [S.Zero] * (maximum_order - outside_order + 1)
            groups[key][part_order] = groups[key][part_order] + coefficient

    # epsilon**p * sum(epsilon**r * field_part[r], r=0,...,R-p)
    # becomes epsilon**p * field, with a remainder O(epsilon**(R+1)).
    # Check every required partner before making this replacement.
    restored_terms = []
    for key in groups:
        outside_order, full_term = key
        coefficients = groups[key]
        common_coefficient = cancel(coefficients[0])
        for order in range(1, len(coefficients)):
            if cancel(coefficients[order] - common_coefficient) != 0:
                raise ValueError(
                    "Cannot restore " + str(full_term)
                    + ": expansion parts do not match at order " + str(order)
                    + " with outside epsilon power " + str(outside_order) + "."
                )
        restored_terms.append(epsilon**outside_order * common_coefficient * full_term)

    return canon_bp(TensAdd(*restored_terms).expand())


print("Step 6: Summing the equations and restoring full macroscopic quantities...")
continuityEquation = sum_orders(continuityEquationsProcessed)
momentumEquation = sum_orders(momentumEquationsProcessed)
print("Step 6 finished. The omitted terms are O(epsilon**" + str(R + 1) + ").")
print()


# STEP 7: Convert to physical units and normalize the equations.
# Keep the lattice fields above unchanged. These new fields have no stars.
rho_physical = Symbol("rho_physical")
rho_u_physical = TensorHead("rho_u_physical", [space])
rho_uu_physical = TensorHead("rho_uu_physical", [space, space],
    TensorSymmetry.fully_symmetric(2))
nu = Symbol("nu")
# This is the physical reference density rho_0, not rho_part[0].
rho_reference = Symbol("rho_reference")


def convert_to_physical(equation, equation_type):
    """Convert a Step 6 equation; return its left side and remainder order.

    equation_type is "continuity" or "momentum". Derivative markers still
    act on whole products, and their coordinates are already physical.
    """
    # Normalize by the coefficient of the main physical time derivative.
    if equation_type == "continuity":
        normalization = epsilon**2 * Delta_t_0 / rho_reference
        m = 2
    elif equation_type == "momentum":
        normalization = epsilon**3 * Delta_t_0**2 / (rho_reference * Delta_x_0)
        m = 3
    else:
        raise ValueError('equation_type must be "continuity" or "momentum".')

    remainder_order = R + 1 - m
    if remainder_order <= 0:
        raise ValueError("Step 7 requires R >= " + str(m) + " for " + equation_type + ".")

    # Density and relaxation time are scalars.
    equation = sympify(equation)
    substitutions = {
        rho: rho_physical / rho_reference,
        tau: S.Half + 3 * nu * Delta_t_0 / Delta_x_0**2,
    }

    # Momentum and momentum flux keep their indices and contractions.
    for tensor in equation.atoms(Tensor):
        indices = tensor.get_indices()
        if tensor.component == rho_u:
            substitutions[tensor] = (
                epsilon * Delta_t_0 / (rho_reference * Delta_x_0)
                * rho_u_physical(*indices)
            )
        elif tensor.component == rho_uu:
            substitutions[tensor] = (
                epsilon**2 * Delta_t_0**2 / (rho_reference * Delta_x_0**2)
                * rho_uu_physical(*indices)
            )

    equation = equation.xreplace(substitutions)
    equation = canon_bp((equation / normalization).expand())

    # Keep only powers below the new remainder order. A scalar coefficient
    # can contain several epsilon powers, so inspect its expanded terms.
    # Negative powers (in particular the pressure term) must be retained.
    if isinstance(equation, (Add, TensAdd)):
        terms = equation.args
    else:
        terms = [equation]

    kept_terms = []
    for term in terms:
        if isinstance(term, TensExpr):
            scalar = term.coeff
            tensor_product = term.nocoeff
        else:
            scalar = term
            tensor_product = S.One

        for scalar_term in Add.make_args(scalar.expand()):
            power = scalar_term.as_powers_dict().get(epsilon, 0)
            if power < remainder_order:
                kept_terms.append(scalar_term * tensor_product)

    result = canon_bp(TensAdd(*kept_terms).expand())
    return result, remainder_order


def print_latex(equation, remainder_order=None):
    """Print expansion parts or full fields in the same equation format.

    Pass remainder_order=R+1 for the equations restored in Step 6.
    For Step 7, pass the remainder order returned by convert_to_physical.
    Without this argument, the right side is zero as in Steps 1-5.
    Lattice fields and tau receive stars; physical fields do not.
    Derivative coordinates stay physical in both cases.
    """
    from sympy import expand, latex

    symbol_names = {
        tau: r"\tau^\star",
        Delta_x_0: r"\Delta x_0",
        Delta_t_0: r"\Delta t_0",
        rho_reference: r"\rho_0",
    }

    equation = canon_bp(sympify(equation).expand())
    if isinstance(equation, (Add, TensAdd)):
        terms = equation.args
    else:
        terms = [equation]

    # Keep free indices such as q. Rename dummy indices to j, k, l, ...
    free_labels = {}
    if isinstance(equation, TensExpr):
        for index in equation.get_free_indices():
            key = index if index.is_up else -index
            free_labels[key] = latex(Symbol(str(index.name)))
    dummy_letters = "jklmnopqrstuvwxyzabcdefgh"

    # First collect the scalar coefficient of each displayed expression.
    coefficients = {}
    for term in terms:
        if term == 0:
            continue

        spatial_indices = []
        deltas = []
        tensor_field = None

        if isinstance(term, TensExpr):
            scalar = term.coeff
            indices = term.get_indices()
            labels = free_labels.copy()

            for first, second in term.dum:
                index = indices[first]
                key = index if index.is_up else -index
                for letter in dummy_letters:
                    if letter not in labels.values():
                        labels[key] = letter
                        break
                else:
                    raise ValueError("Not enough index letters.")

            # Separate spatial derivatives, delta tensors and the field.
            position = 0
            for head in term.components:
                letters = []
                for index in indices[position:position + head.rank]:
                    key = index if index.is_up else -index
                    letters.append(labels[key])
                position = position + head.rank

                if head == Dx:
                    spatial_indices.append(letters[0])
                    continue

                name = str(head.name)
                if head == space.metric or (name.startswith("delta") and name[5:].isdigit()):
                    deltas.append(r"\delta_{" + " ".join(letters) + "}")
                    continue

                if tensor_field is not None:
                    raise ValueError("Expected only one macroscopic field per term.")
                if head in rho_u_part:
                    order = rho_u_part.index(head)
                    tensor_field = r"\left(\rho u_{" + letters[0] + r"}\right)^{\star (" + str(order) + ")}"
                elif head in rho_uu_part:
                    order = rho_uu_part.index(head)
                    tensor_field = (r"\left(\rho u_{" + letters[0] + "} u_{" + letters[1]
                                    + r"}\right)^{\star (" + str(order) + ")}")
                elif head in (rho_u, rho_u_physical):
                    tensor_field = r"\left(\rho u_{" + letters[0] + r"}\right)"
                    if head == rho_u:
                        tensor_field = tensor_field + r"^\star"
                elif head in (rho_uu, rho_uu_physical):
                    tensor_field = (r"\left(\rho u_{" + letters[0] + "} u_{" + letters[1]
                                    + r"}\right)")
                    if head == rho_uu:
                        tensor_field = tensor_field + r"^\star"
                else:
                    raise ValueError("Unexpected tensor in the processed equation: " + name)
        else:
            scalar = term

        # A tensor coefficient can contain several densities or time orders.
        # Separate them before formatting their derivatives.
        for scalar_term in Add.make_args(expand(scalar)):
            time_count = int(scalar_term.as_powers_dict().get(Dt, 0))
            coefficient = scalar_term / Dt**time_count
            field = tensor_field

            for order in range(len(rho_part)):
                if coefficient.has(rho_part[order]):
                    if field is not None or coefficient.as_powers_dict().get(rho_part[order]) != 1:
                        raise ValueError("Expected only one macroscopic field per term.")
                    field = r"\rho^{\star (" + str(order) + ")}"
                    coefficient = coefficient / rho_part[order]

            if coefficient.has(rho):
                if field is not None or coefficient.as_powers_dict().get(rho) != 1:
                    raise ValueError("Expected only one macroscopic field per term.")
                field = r"\rho^\star"
                coefficient = coefficient / rho

            if coefficient.has(rho_physical):
                if field is not None or coefficient.as_powers_dict().get(rho_physical) != 1:
                    raise ValueError("Expected only one macroscopic field per term.")
                field = r"\rho"
                coefficient = coefficient / rho_physical

            if field is None:
                raise ValueError("No macroscopic field found in this term.")

            # All derivative markers act on the whole displayed field.
            derivative_count = time_count + len(spatial_indices)
            body = field
            if derivative_count > 0:
                numerator = r"\partial"
                if derivative_count > 1:
                    numerator = numerator + "^{" + str(derivative_count) + "}"

                denominator = []
                if time_count == 1:
                    denominator.append(r"\partial t")
                elif time_count > 1:
                    denominator.append(r"\partial t^{" + str(time_count) + "}")
                for letter in spatial_indices:
                    denominator.append(r"\partial x_{" + letter + "}")

                body = (r"\frac{" + numerator + " " + field + "}{"
                        + r"\, ".join(denominator) + "}")

            if len(deltas) > 0:
                body = " ".join(deltas) + " " + body
            if body not in coefficients:
                coefficients[body] = S.Zero
            coefficients[body] = coefficients[body] + coefficient

    # Put expressions with the same coefficient inside one bracket.
    groups = {}
    for body in coefficients:
        coefficient = expand(coefficients[body])
        if coefficient == 0:
            continue
        if coefficient not in groups:
            groups[coefficient] = []
        groups[coefficient].append(body)

    print(r"\begin{equation}")
    print(r"\begin{gathered}")
    first_group = True

    for coefficient in groups:
        if coefficient.could_extract_minus_sign():
            sign = "- "
            magnitude = -coefficient
        elif first_group:
            sign = ""
            magnitude = coefficient
        else:
            sign = "+ "
            magnitude = coefficient

        body = r"\left( " + " + ".join(groups[coefficient]) + r" \right)"
        if magnitude != 1:
            coefficient_text = latex(magnitude, symbol_names=symbol_names)
            if magnitude.is_Add:
                coefficient_text = r"\left( " + coefficient_text + r" \right)"
            body = coefficient_text + " " + body

        if not first_group:
            print(r"\\")
        print(sign + body)
        first_group = False

    if first_group:
        print("0")
    if remainder_order is None:
        print("= 0")
    else:
        print(r"= \mathcal{O}(\epsilon^{" + str(remainder_order) + "})")
    print(r"\end{gathered}")
    print(r"\end{equation}")
	
for r in range(R + 1):
    print("% Continuity equation, r =", r)
    print_latex(continuityEquationsProcessed[r])
    print()

for r in range(R + 1):
    print("% Momentum equation, r =", r)
    print_latex(momentumEquationsProcessed[r])
    print()

print("% Combined continuity equation (Step 6), R =", R)
print_latex(continuityEquation, remainder_order=R+1)
print()

print("% Combined momentum equation (Step 6), R =", R)
print_latex(momentumEquation, remainder_order=R+1)
print()

print("Step 7: Converting to physical units and normalizing the equations...")
continuityEquationPhysical, continuityPhysicalRemainderOrder = convert_to_physical(
    continuityEquation, "continuity")
momentumEquationPhysical, momentumPhysicalRemainderOrder = convert_to_physical(
    momentumEquation, "momentum")
print("Step 7 finished.")
print()

print("% Physical continuity equation (Step 7), R =", R)
print_latex(continuityEquationPhysical, remainder_order=continuityPhysicalRemainderOrder)
print()

print("% Physical momentum equation (Step 7), R =", R)
print_latex(momentumEquationPhysical, remainder_order=momentumPhysicalRemainderOrder)
print()
