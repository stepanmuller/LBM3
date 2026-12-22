R = 5

from sympy import S, Symbol, binomial, factorial
from sympy.tensor.tensor import TensorHead, TensorIndex, TensorIndexType, TensorSymmetry
from sympy import Add, Mul, sympify
from sympy.tensor.tensor import Tensor, TensAdd, TensMul, TensExpr
from sympy.tensor.tensor import canon_bp
import evaluate_feq_sum as equilibrium_moments
import copy

space = TensorIndexType("Space", dim=3, metric_symmetry=1)
c = TensorHead("c", [space])

# ---------------------------------------------------------------------------
# 1. Define derivative markers, epsilon, and the LHSCoefficients of the f expansion.
# ---------------------------------------------------------------------------
epsilon = Symbol("epsilon")
Dt = Symbol("D_t")
Dx = TensorHead("D_x", [space])
tau = Symbol("tau")

# Derivative markers act on the whole product of fields in each term.

# f[p] represents f^(p)(x, t).
# We do not represent the i index in sympy. We then handle the sums over i manually.
# Its coordinate dependence is implicit; derivatives remain unevaluated.
f = []
feq = []
rho = []
u = []
momentum = []
rho_uu = []

# LHSCoefficients[p] will contain everything multiplying epsilon**p.
LHSCoefficients = []

for p in range(R + 1):
	f.append(Symbol("f_" + str(p)))
	feq.append(Symbol("feq_" + str(p)))
	rho.append(Symbol("rho_" + str(p)))
	u.append(TensorHead("u_" + str(p), [space]))
	momentum.append(TensorHead("rho_u_" + str(p), [space]))
	# rho_uu[p](j, k) represents the whole coefficient (rho u_j u_k)^(p).
	rho_uu.append(TensorHead("rho_uu_" + str(p), [space, space],
		TensorSymmetry.fully_symmetric(2)))
	LHSCoefficients.append(S.Zero)

# ---------------------------------------------------------------------------
# 2. Expand each power r of the Taylor operator.
# ---------------------------------------------------------------------------
print("Step 1: expanding the Taylor operator...", flush=True)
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

# for r in range(R+1):
# 	print("Full left side, r =", r, ":")
# 	print(LHSCoefficients[r])
# 	print()
	
print("Step 1 finished.", flush=True)

# STEP 2: Find lower order substitutions
print("Step 2: finding lower-order substitutions...", flush=True)
lowerOrderSubstitutions = LHSCoefficients.copy()
for r in range(R+1):
	# subtract f which is the same on both sides
	lowerOrderSubstitutions[r] = lowerOrderSubstitutions[r] - f[r]
	lowerOrderSubstitutions[r] = - tau * lowerOrderSubstitutions[r] 
	lowerOrderSubstitutions[r] = lowerOrderSubstitutions[r] + feq[r]
	
# for r in range(R+1):
# 	print("Lower order substitution, r =", r, ":")
# 	print(lowerOrderSubstitutions[r])
# 	print()
	
print("Step 2 finished.", flush=True)

# STEP 3: Form continuity equations
print("Step 3: forming continuity equations...", flush=True)
continuityEquations = LHSCoefficients.copy()
for r in range(R+1):
	# subtract f which is the same on both sides
	continuityEquations[r] = continuityEquations[r] - f[r]
	# we just imagine summing it over i here, no need to do it in sympy

# for r in range(R+1):
# 	print("Continuity equation, r =", r, ":")
# 	print(continuityEquations[r])
# 	print()
	
print("Step 3 finished.", flush=True)

# STEP 4: Form momentum equations
print("Step 4: forming momentum equations...", flush=True)
momentumEquations = LHSCoefficients.copy()
q = TensorIndex("q", space)
for r in range(R+1):
	# subtract f which is the same on both sides
	momentumEquations[r] = momentumEquations[r] - f[r]
	momentumEquations[r] = momentumEquations[r] * c(q)
	# we just imagine summing it over i here, no need to do it in sympy

# for r in range(R+1):
# 	print("Momentum equation, r =", r, ":")
# 	print(momentumEquations[r])
# 	print()
	
print("Step 4 finished.", flush=True)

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
			replacement = rho[order]
			
		# If this term contains one c factor, convert to momentum
		if len(velocity_indices) == 1:
			j = velocity_indices[0]
			replacement = momentum[order](j)
		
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
			replacement = rho[order]
		elif len(velocity_indices) == 1:
			j = velocity_indices[0]
			replacement = momentum[order](j)
		elif len(velocity_indices) == 2:
			j = velocity_indices[0]
			k = velocity_indices[1]
			replacement = rho_uu[order](j, k)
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


print("Step 5: eliminating distributions...", flush=True)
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

print("Distribution elimination finished.", flush=True)

# All f substitutions are finished. Convert the remaining feq terms once.
print("Converting equilibrium moments...", flush=True)
for r in range(R+1):
	continuityEquationsProcessed[r] = convert_feq(continuityEquationsProcessed[r])
	momentumEquationsProcessed[r] = convert_feq(momentumEquationsProcessed[r])
	
print("Step 5 finished.", flush=True)

# for r in range(R+1):
# 	print("Processed continuity equation, r =", r, ":")
# 	print(continuityEquationsProcessed[r])
# 	print()

# for r in range(R+1):
# 	print("Processed momentum equation, r =", r, ":")
# 	print(momentumEquationsProcessed[r])
# 	print()
	
def print_latex(equation):
    """Print a processed macroscopic expression as an equation equal to zero."""
    from sympy import expand, latex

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
                if head in momentum:
                    order = momentum.index(head)
                    tensor_field = r"\left(\rho u_{" + letters[0] + r"}\right)^{(" + str(order) + ")}"
                elif head in rho_uu:
                    order = rho_uu.index(head)
                    tensor_field = (r"\left(\rho u_{" + letters[0] + "} u_{" + letters[1]
                                    + r"}\right)^{(" + str(order) + ")}")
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

            for order in range(len(rho)):
                if coefficient.has(rho[order]):
                    if field is not None or coefficient.as_powers_dict().get(rho[order]) != 1:
                        raise ValueError("Expected only one macroscopic field per term.")
                    field = r"\rho^{(" + str(order) + ")}"
                    coefficient = coefficient / rho[order]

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
            coefficient_text = latex(magnitude)
            if magnitude.is_Add:
                coefficient_text = r"\left( " + coefficient_text + r" \right)"
            body = coefficient_text + " " + body

        if not first_group:
            print(r"\\")
        print(sign + body)
        first_group = False

    if first_group:
        print("0")
    print("= 0")
    print(r"\end{gathered}")
    print(r"\end{equation}")
	
# for r in range(min(R, 3) + 1):
#     print("% Continuity equation, r =", r)
#     print_latex(continuityEquationsProcessed[r])
#     print()

# for r in range(min(R, 3) + 1):
#     print("% Momentum equation, r =", r)
#     print_latex(momentumEquationsProcessed[r])
#     print()
	
	

# ---------------------------------------------------------------------------
# STEP 6: Expand compound coefficients and attach derivatives to single fields.
#
# A derivative family is a list indexed by the epsilon order, just like u/rho.
# For example:
#     u_t1_x2 = derivative_family("u", 1, 2)
#     u_t1_x2[r](j, -k, -l)
# represents d_t d_k d_l u_j^(r). Spatial derivative slots use the same
# index signs as the old Dx factors. Time derivatives add no tensor indices.
# ---------------------------------------------------------------------------
derivative_families = {("rho", 0, 0): rho, ("u", 0, 0): u}
derivative_fields = {}
for r in range(R + 1):
    derivative_fields[rho[r]] = ("rho", r, 0, 0)
    derivative_fields[u[r]] = ("u", r, 0, 0)


def derivative_family(field, time_order=0, space_order=0):
    """Return the list of fields with these derivative orders, indexed by r."""
    if field not in ("rho", "u"):
        raise ValueError("The field must be 'rho' or 'u'.")
    for order in (time_order, space_order):
        if not isinstance(order, int) or order < 0:
            raise ValueError("Derivative orders must be nonnegative integers.")

    key = (field, time_order, space_order)
    if key in derivative_families:
        return derivative_families[key]

    family = []
    name = field + "_t" + str(time_order) + "_x" + str(space_order)
    for r in range(R + 1):
        if field == "rho" and space_order == 0:
            item = Symbol(name + "_" + str(r))
        else:
            if field == "rho":
                rank = space_order
                symmetry = TensorSymmetry.fully_symmetric(space_order)
            else:
                rank = 1 + space_order
                # The first slot is the velocity component. Only the remaining
                # spatial derivative slots may be permuted with each other.
                symmetry = TensorSymmetry.direct_product(1, space_order)
            item = TensorHead(name + "_" + str(r), [space] * rank, symmetry)
        family.append(item)
        derivative_fields[item] = (field, r, time_order, space_order)

    derivative_families[key] = family
    return family


def expanded_terms(equation):
    """Split scalar and tensor sums, including sums in tensor coefficients."""
    equation = sympify(equation).expand()
    if isinstance(equation, (Add, TensAdd)):
        terms = equation.args
    else:
        terms = [equation]

    result = []
    for term in terms:
        if isinstance(term, TensMul) and isinstance(term.coeff, Add):
            for coefficient in term.coeff.args:
                result.append(coefficient * term.nocoeff)
        elif term != 0:
            result.append(term)
    return result


def normalize_expanded(equation):
    """Expand products, contract ordinary deltas and combine equivalent terms."""
    equation = sympify(equation).expand()
    if isinstance(equation, TensExpr):
        equation = equation.contract_metric(space.metric)
    return canon_bp(equation)


def is_constant_tensor(head):
    """The lattice delta tensors do not depend on position or time."""
    name = str(head.name)
    return head == space.metric or (name.startswith("delta") and name[5:].isdigit())


def expand_compound(field):
    """Expand (rho*u)^(r) or (rho*u*u)^(r), without differentiating anything."""
    if field in rho:
        return field
    if not isinstance(field, Tensor):
        raise ValueError("Expected density, momentum or a rho_uu coefficient.")

    indices = field.get_indices()
    terms = []
    if field.component in momentum:
        r = momentum.index(field.component)
        for a in range(r + 1):
            terms.append(rho[a] * u[r - a](indices[0]))
    elif field.component in rho_uu:
        r = rho_uu.index(field.component)
        for a in range(r + 1):
            for b in range(r - a + 1):
                terms.append(rho[a] * u[b](indices[0]) * u[r - a - b](indices[1]))
    else:
        raise ValueError("Expected a momentum or rho_uu coefficient.")
    return TensAdd(*terms)


def _differentiate_factor(expression, spatial_index):
    """Apply one derivative; None means time, otherwise use a fresh index."""
    if isinstance(expression, Tensor):
        field_key = expression.component
        indices = list(expression.get_indices())
    else:
        field_key = expression
        indices = []

    # A field may already carry any number of derivatives.
    if field_key in derivative_fields:
        field, r, time_order, space_order = derivative_fields[field_key]
        if spatial_index is None:
            time_order = time_order + 1
        else:
            space_order = space_order + 1
            indices.append(spatial_index)
        family = derivative_family(field, time_order, space_order)
        if field == "rho" and space_order == 0:
            return family[r]
        return family[r](*indices)

    # Linearity.
    if isinstance(expression, (Add, TensAdd)):
        terms = []
        for term in expression.args:
            terms.append(_differentiate_factor(term, spatial_index))
        return TensAdd(*terms)

    # Product rule: differentiate each factor once, keeping the others.
    if isinstance(expression, (Mul, TensMul)):
        factors = list(expression.args)
        terms = []
        for position in range(len(factors)):
            derivative = _differentiate_factor(factors[position], spatial_index)
            if derivative == 0:
                continue
            new_factors = factors.copy()
            new_factors[position] = derivative
            # Assemble all factors together so SymPy can protect dummy indices.
            terms.append(TensMul(*new_factors))
        return TensAdd(*terms)

    # SymPy can combine repeated scalar factors into integer powers.
    if expression.is_Pow:
        base, exponent = expression.args
        derivative = _differentiate_factor(base, spatial_index)
        if derivative == 0:
            return S.Zero
        if not exponent.is_Integer:
            raise ValueError("Only integer powers of fields are supported.")
        return exponent * base**(exponent - 1) * derivative

    if isinstance(expression, Tensor):
        if is_constant_tensor(expression.component):
            return S.Zero
        raise ValueError("Unregistered tensor field: " + str(expression.component))
    if expression == Dt or expression in f or expression in feq:
        raise ValueError("Convert the processed equation before differentiating it.")
    if expression.is_Number or isinstance(expression, Symbol):
        # Unregistered scalar symbols are constant parameters such as tau.
        return S.Zero
    raise ValueError("Unsupported expression in differentiation: " + str(expression))


def differentiate(equation, time_order=0, spatial_indices=()):
    """Differentiate an expanded equation, with full product rules.

    Examples (j, k belong to space):
        differentiate(equation, time_order=2)
        differentiate(equation, spatial_indices=[j, -j])  # Laplacian
        differentiate(equation * rho[0], spatial_indices=[-j, -k])
        differentiate(equation * u[0](j), spatial_indices=[-j])

    The last example takes a divergence. Supply the actual derivative-slot
    indices, including their signs, as with Dx. No derivatives change r.
    """
    if not isinstance(time_order, int) or time_order < 0:
        raise ValueError("time_order must be a nonnegative integer.")
    spatial_indices = list(spatial_indices)
    for index in spatial_indices:
        if not isinstance(index, TensorIndex) or index.tensor_index_type != space:
            raise ValueError("Spatial derivatives require TensorIndex objects from space.")

    result = normalize_expanded(equation)
    for number in range(time_order):
        result = normalize_expanded(_differentiate_factor(result, None))

    for index in spatial_indices:
        # Differentiate with a fresh free index first. Afterwards the metric
        # connects it to the requested index. This protects existing dummy
        # sums even if the requested name happens to be S_0, S_1, etc.
        names = {str(index.name)}
        for old_index in result.atoms(TensorIndex):
            names.add(str(old_index.name))
        number = 0
        while "derivative" + str(number) in names:
            number = number + 1
        fresh = TensorIndex("derivative" + str(number), space)
        result = _differentiate_factor(result, fresh)
        if result != 0:
            result = space.metric(-fresh, index) * result
        result = normalize_expanded(result)

    return result


def convert_to_derivatives(equation):
    """Expand compound coefficients, then apply the old derivative markers."""
    result_terms = []
    converted = {}
    for term in expanded_terms(equation):
        if isinstance(term, TensExpr):
            coefficient = term.coeff
            heads = term.components
            indices = term.get_indices()
        else:
            coefficient = term
            heads = []
            indices = []

        time_order = coefficient.as_powers_dict().get(Dt, S.Zero)
        if not time_order.is_Integer or time_order < 0:
            raise ValueError("Expected a nonnegative integer power of D_t.")
        coefficient = coefficient / Dt**time_order
        spatial_indices = []
        constants = []
        field = None
        position = 0
        for head in heads:
            slots = indices[position:position + head.rank]
            position = position + head.rank
            if head == Dx:
                spatial_indices.append(slots[0])
            elif head in momentum or head in rho_uu:
                if field is not None:
                    raise ValueError("Expected one compound field per processed term.")
                field = head(*slots)
            elif is_constant_tensor(head):
                constants.append(head(*slots))
            else:
                raise ValueError("Unexpected tensor in a processed equation: " + str(head))

        for r in range(R + 1):
            if coefficient.has(rho[r]):
                if field is not None or coefficient.as_powers_dict().get(rho[r]) != 1:
                    raise ValueError("Expected one density or compound field per term.")
                field = rho[r]
                coefficient = coefficient / rho[r]
        if field is None:
            raise ValueError("No macroscopic field found in a processed term.")

        # These are deliberately separate steps: first expand the epsilon
        # coefficient; then differentiate the resulting products of fields.
        key = (field, int(time_order), tuple(spatial_indices), tuple(constants))
        if key not in converted:
            fields = expand_compound(field)
            # Delta tensors are constant, so including them here allows their
            # contractions and symmetries to simplify every derivative pass.
            fields = TensMul(*constants, fields)
            converted[key] = differentiate(fields, int(time_order), spatial_indices)
        result_terms.append(coefficient * converted[key])

    return normalize_expanded(TensAdd(*result_terms))


# ---------------------------------------------------------------------------
# LaTeX output for the new representation. The old print_latex remains usable
# on continuityEquationsProcessed and momentumEquationsProcessed.
# ---------------------------------------------------------------------------
def print_latex_expanded(equation):
    """Print elementary field derivatives, using equation/gathered and ^(r)."""
    from sympy import latex

    equation = normalize_expanded(equation)
    free_labels = {}
    if isinstance(equation, TensExpr):
        for index in equation.get_free_indices():
            free_labels[str(index.name)] = latex(Symbol(str(index.name)))

    def field_text(key, slots):
        field, r, time_order, space_order = derivative_fields[key]
        if field == "rho":
            body = r"\rho^{(" + str(r) + ")}"
            derivative_slots = slots
        else:
            body = r"u_{" + slots[0] + "}^{(" + str(r) + ")}"
            derivative_slots = slots[1:]
        total = time_order + space_order
        if total == 0:
            return body
        numerator = r"\partial"
        if total > 1:
            numerator = numerator + "^{" + str(total) + "}"
        denominator = []
        if time_order == 1:
            denominator.append(r"\partial t")
        elif time_order > 1:
            denominator.append(r"\partial t^{" + str(time_order) + "}")
        for slot in derivative_slots:
            denominator.append(r"\partial x_{" + slot + "}")
        return (r"\frac{" + numerator + " " + body + "}{"
                + r"\, ".join(denominator) + "}")

    coefficients = {}
    for term in expanded_terms(equation):
        labels = free_labels.copy()
        if isinstance(term, TensExpr):
            coefficient = term.coeff
            indices = term.get_indices()
            heads = term.components
            for first, second in term.dum:
                name = str(indices[first].name)
                for letter in "jklmnopqrstuvwxyzabcdefgh":
                    if letter not in labels.values():
                        labels[name] = letter
                        break
                else:
                    raise ValueError("Not enough index letters for LaTeX output.")
        else:
            coefficient = term
            indices = []
            heads = []

        pieces = []
        # Scalar fields (including pure time derivatives) may occur as powers.
        for factor, exponent in coefficient.as_powers_dict().items():
            if factor not in derivative_fields:
                continue
            body = field_text(factor, [])
            if exponent != 1:
                body = r"\left(" + body + r"\right)^{" + latex(exponent) + "}"
            pieces.append(body)
            coefficient = coefficient / factor**exponent

        position = 0
        for head in heads:
            slots = []
            for index in indices[position:position + head.rank]:
                slots.append(labels[str(index.name)])
            position = position + head.rank
            if head in derivative_fields:
                pieces.append(field_text(head, slots))
            elif is_constant_tensor(head):
                pieces.append(r"\delta_{" + " ".join(slots) + "}")
            else:
                raise ValueError("Unexpected tensor in expanded LaTeX output: " + str(head))

        body = " ".join(pieces)
        if not body:
            body = "1"
        if body not in coefficients:
            coefficients[body] = S.Zero
        coefficients[body] = coefficients[body] + coefficient

    # Combine coefficients of the same displayed product before grouping.
    groups = {}
    for body, coefficient in coefficients.items():
        coefficient = coefficient.expand()
        if coefficient == 0:
            continue
        if coefficient not in groups:
            groups[coefficient] = []
        groups[coefficient].append(body)

    print(r"\begin{equation}")
    print(r"\begin{gathered}")
    first_group = True
    for coefficient, bodies in groups.items():
        if coefficient.could_extract_minus_sign():
            sign = "- "
            magnitude = -coefficient
        else:
            sign = "" if first_group else "+ "
            magnitude = coefficient
        body = r"\left( " + " + ".join(bodies) + r" \right)"
        if magnitude != 1:
            factor = latex(magnitude)
            if magnitude.is_Add:
                factor = r"\left( " + factor + r" \right)"
            body = factor + " " + body
        if not first_group:
            print(r"\\")
        print(sign + body)
        first_group = False
    if first_group:
        print("0")
    print("= 0")
    print(r"\end{gathered}")
    print(r"\end{equation}")


print("Step 6: expanding compound coefficients and derivatives...", flush=True)
continuityEquationsExpanded = []
momentumEquationsExpanded = []
for r in range(R + 1):
    print("  Continuity, r =", r, "...", flush=True)
    continuityEquationsExpanded.append(convert_to_derivatives(continuityEquationsProcessed[r]))
    print("  Momentum, r =", r, "...", flush=True)
    momentumEquationsExpanded.append(convert_to_derivatives(momentumEquationsProcessed[r]))
print("Step 6 finished.", flush=True)

for r in range(3):
     print("Expanded continuity equation, r =", r)
     print(continuityEquationsExpanded[r])
     print_latex_expanded(continuityEquationsExpanded[r])
     print("Expanded momentum equation, r =", r)
     print(momentumEquationsExpanded[r])
     print_latex_expanded(momentumEquationsExpanded[r])

# Examples for later use (with TensorIndex objects j and k):
# u_t1_x2 = derivative_family("u", 1, 2)
# example = differentiate(momentumEquationsExpanded[3] * rho[0], time_order=1)
# example = differentiate(example, spatial_indices=[-j, -k])
# print_latex_expanded(example)
