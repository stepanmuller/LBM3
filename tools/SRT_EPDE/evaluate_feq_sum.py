"""Evaluate a D3Q27 equilibrium moment using abstract SymPy tensors.

Place this file beside d3q27_lattice_sums.py.
The input is the integrand, for example c(j)*c(k)*c(l)*f_eq.
The function evaluate_feq_sum performs the sum over populations.
The population label i is implicit in c, w and f_eq; all explicit
indices are spatial tensor indices. Extended-delta identities are
not applied, apart from permutation symmetry.
"""

from sympy import Add, Indexed, Rational, S, Sum, Symbol, latex, sympify
from sympy.tensor.tensor import (
	TensorHead, TensorIndex, TensorIndexType, TensorSymmetry,
	TensAdd, TensExpr, tensor_indices,
)

from d3q27_lattice_sums import weighted_moment, delta_products


# ---------------------------------------------------------------------------
# Symbols shared by the input, equilibrium prescription and final expression.
# c is the lattice velocity of one unspecified population i.
# u is the macroscopic velocity. Both are spatial vectors.
# ---------------------------------------------------------------------------
space = TensorIndexType("Space", dim=3, metric_symmetry=1)
delta = space.metric
rho = Symbol("rho")
cs2 = Rational(1, 3)

c = TensorHead("c", [space])
u = TensorHead("u", [space])
w = Symbol("w")
f_eq = Symbol("f_eq")


# ---------------------------------------------------------------------------
# Helper: scalar sums and tensor sums are different SymPy classes.
# Return the separate terms in either case.
# ---------------------------------------------------------------------------
def expanded_terms(expression):
	expression = expression.expand()
	if isinstance(expression, (Add, TensAdd)):
		return list(expression.args)
	return [expression]


# ---------------------------------------------------------------------------
# Step 1: prescribe the equilibrium as an abstract tensor expression.
# Every spatial index here is contracted. SymPy renames these dummy
# indices when necessary while combining this with the input expression.
# ---------------------------------------------------------------------------
def equilibrium():
	a, b = tensor_indices("a b", space)

	linear = c(a) * u(-a) / cs2
	quadratic = c(a) * c(b) * u(-a) * u(-b) / (2 * cs2**2)
	speed_squared = u(a) * u(-a) / (2 * cs2)

	return w * rho * (1 + linear + quadratic - speed_squared)


def insert_equilibrium(expression):
	"""Insert f_eq into an integrand, without evaluating the population sum."""
	expression = sympify(expression)
	if expression.has(Sum, Indexed):
		raise ValueError("Provide a tensor integrand such as c(j)*c(k)*f_eq, without Sum.")

	for index in expression.atoms(TensorIndex):
		if index.tensor_index_type != space:
			raise ValueError("Use spatial indices belonging to this module's space.")

	# Each input term must contain exactly one f_eq factor.
	for term in expanded_terms(expression):
		if term == 0:
			continue
		if isinstance(term, TensExpr):
			coefficient = term.coeff
		else:
			coefficient = term

		if (coefficient.as_powers_dict().get(f_eq, 0) != 1
				or (coefficient / f_eq).has(f_eq)):
			raise ValueError("Each input term must contain exactly one f_eq factor.")

	return expression.subs(f_eq, equilibrium()).expand()


# ---------------------------------------------------------------------------
# Step 2: translate the existing lattice-sum result into tensor objects.
# Each block contains positions in the supplied list of spatial indices.
# Their upper/lower signs are preserved. No moment results are stored.
# ---------------------------------------------------------------------------
def lattice_sum(indices):
	coefficients = weighted_moment(len(indices))
	terms = []

	for split in coefficients:
		for product in delta_products(split):
			term = coefficients[split]

			for block in product:
				block_indices = []
				for position in block:
					block_indices.append(indices[position])

				rank = len(block)
				if rank == 2:
					head = delta
				else:
					head = TensorHead(
						"delta" + str(rank),
						[space] * rank,
						TensorSymmetry.fully_symmetric(rank),
					)

				term = term * head(*block_indices)

			terms.append(term)

	# Assemble the sum once, instead of rebuilding it after every term.
	return TensAdd(*terms)


# ---------------------------------------------------------------------------
# Step 3: evaluate one term of the expanded integrand.
# Replace w*c(j)*c(k)*... by its lattice sum, retaining the other factors.
# Spatial contractions already exist in SymPy; no index conversion is needed.
# ---------------------------------------------------------------------------
def evaluate_weighted_term(term):
	if isinstance(term, TensExpr):
		coefficient = term.coeff
		heads = term.components
		indices = term.get_indices()
	else:
		coefficient = term
		heads = []
		indices = []

	if (coefficient.as_powers_dict().get(w, 0) != 1
			or (coefficient / w).has(w)):
		raise ValueError("Each expanded term must contain exactly one w factor.")

	c_indices = []
	other_factors = []
	position = 0

	# The index list contains the slots of each tensor head in order.
	for head in heads:
		head_indices = indices[position:position + head.rank]
		position = position + head.rank

		if head == c:
			c_indices.append(head_indices[0])
		else:
			other_factors.append(head(*head_indices))

	result = (coefficient / w) * lattice_sum(c_indices)
	for factor in other_factors:
		result = result * factor

	return result


# ---------------------------------------------------------------------------
# Main function: abstract tensor integrand in, population-summed tensor out.
# Only ordinary metric contraction and permutation symmetry are used.
# ---------------------------------------------------------------------------
def evaluate_feq_sum(expression):
	expanded = insert_equilibrium(expression)
	terms = []

	for term in expanded_terms(expanded):
		if term != 0:
			terms.append(evaluate_weighted_term(term))

	result = TensAdd(*terms).expand()
	if isinstance(result, TensExpr):
		result = result.contract_metric(delta)
	if isinstance(result, TensExpr):
		result = result.canon_bp()

	return result


# ---------------------------------------------------------------------------
# LaTeX output: the original population sum equals the macroscopic result.
# Use Cartesian subscripts, bracket equal-coefficient groups, and insert
# a line break only between complete groups. This changes presentation only.
# ---------------------------------------------------------------------------
def print_latex(result, integrand):
	"""Print the complete equation, using equation and gathered environments."""
	result = sympify(result)
	integrand = sympify(integrand)

	# Free indices use j, k, l, ... on BOTH sides of the equation.
	# The population index i is reserved. Dummy indices will use a, b, ...
	free_letters = "jklmnopqrstuvwxyzabcdefgh"
	dummy_letters = "abcdefghjklmnopqrstuvwxyz"
	free_labels = {}

	for expression in (integrand, result):
		if not isinstance(expression, TensExpr):
			continue
		for index in expression.get_free_indices():
			key = index if index.is_up else -index
			if key not in free_labels:
				if len(free_labels) == len(free_letters):
					raise ValueError("Not enough index letters for this expression.")
				free_labels[key] = free_letters[len(free_labels)]

	def tensor_text(term):
		"""Format the tensor factors of one term, without its scalar coefficient."""
		if not isinstance(term, TensExpr):
			return ""

		indices = term.get_indices()
		labels = free_labels.copy()

		# Each dummy pair receives one letter, distinct from every free index.
		for first, second in term.dum:
			index = indices[first]
			key = index if index.is_up else -index
			for letter in dummy_letters:
				if letter not in labels.values():
					labels[key] = letter
					break
			else:
				raise ValueError("Not enough index letters for this expression.")

		factors = []
		position = 0
		for head in term.components:
			index_text = ""
			for index in indices[position:position + head.rank]:
				key = index if index.is_up else -index
				index_text = index_text + labels[key]
			position = position + head.rank

			name = str(head.name)
			if head == delta or (name.startswith("delta") and name[5:].isdigit()):
				factor = r"\delta_{" + index_text + "}"
			elif head == c:
				factor = r"c_{i " + index_text + "}"
			else:
				factor = latex(Symbol(name))
				if head.rank > 0:
					factor = factor + "_{" + index_text + "}"
			factors.append(factor)

		return " ".join(factors)

	def signed_text(coefficient, body, first):
		"""Place the sign and scalar coefficient in front of one group."""
		if coefficient.could_extract_minus_sign():
			sign = "- "
			magnitude = -coefficient
		elif first:
			sign = ""
			magnitude = coefficient
		else:
			sign = "+ "
			magnitude = coefficient

		coefficient_text = latex(magnitude, symbol_names={w: r"w_i", f_eq: r"f_i^{eq}"})
		if body == "1":
			return sign + coefficient_text
		if magnitude == 1:
			return sign + body
		if magnitude.is_Add:
			coefficient_text = r"\left( " + coefficient_text + r" \right)"
		return sign + coefficient_text + " " + body

	# Reconstruct the original integrand, including its implicit population i.
	left_terms = []
	for term in expanded_terms(integrand):
		if term == 0:
			continue
		coefficient = term.coeff if isinstance(term, TensExpr) else term
		if (coefficient.as_powers_dict().get(f_eq, 0) != 1
				or (coefficient / f_eq).has(f_eq)):
			raise ValueError("Each integrand term must contain exactly one f_eq factor.")
		body = (tensor_text(term) + r" f_i^{eq}").strip()
		left_terms.append(signed_text(coefficient / f_eq, body, len(left_terms) == 0))

	left_side = " ".join(left_terms)
	if not left_terms:
		left_side = "0"
	elif len(left_terms) > 1:
		left_side = r"\left( " + left_side + r" \right)"
	left_side = r"\sum_i " + left_side

	# Group tensor products with exactly the same scalar coefficient.
	groups = {}
	for term in expanded_terms(result):
		if term == 0:
			continue
		coefficient = term.coeff if isinstance(term, TensExpr) else term
		body = tensor_text(term)
		if body == "":
			body = "1"
		if coefficient not in groups:
			groups[coefficient] = []
		groups[coefficient].append(body)

	print(r"\begin{equation}")
	print(r"\begin{gathered}")
	first_group = True

	for coefficient in groups:
		body = " + ".join(groups[coefficient])
		if body != "1":
			body = r"\left( " + body + r" \right)"
		group_text = signed_text(coefficient, body, first_group)
		if first_group:
			print(left_side + " = " + group_text)
			first_group = False
		else:
			print(r"\\")
			print(group_text)

	if first_group:
		print(left_side + " = 0")

	print(r"\end{gathered}")
	print(r"\end{equation}")


# ---------------------------------------------------------------------------
# Example: sum_i c_ij c_ik c_il f_eq_i.
# The function call performs the population sum; the input is its integrand.
# Add more c factors to evaluate a higher-order equilibrium moment.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
	j, k, l, m, n, o, p = tensor_indices("j k l m n o p", space)
	
	integrand = c(j) * c(k) * c(l) * f_eq
	result = evaluate_feq_sum(integrand)
	print_latex(result, integrand)
	print()
	
	integrand = c(j) * c(k) * c(l) * c(m) * f_eq
	result = evaluate_feq_sum(integrand)
	print_latex(result, integrand)
	print()
	
	integrand = c(j) * c(k) * c(l) * c(m) * c(n) * f_eq
	result = evaluate_feq_sum(integrand)
	print_latex(result, integrand)
	print()
	
	integrand = c(j) * c(k) * c(l) * c(m) * c(n) * c(o) * f_eq
	result = evaluate_feq_sum(integrand)
	print_latex(result, integrand)
	print()
	
	
