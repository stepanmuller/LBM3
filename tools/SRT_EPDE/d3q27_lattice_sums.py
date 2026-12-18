"""Exact weighted velocity moments of the standard D3Q27 lattice.

weighted_moment(order) returns {split: coefficient}. Each split denotes
the sum of all distinct extended-delta products with
those block sizes. All indices are free indices in the lattice Cartesian
frame. Coefficients are exact SymPy rational numbers; zero ones are omitted.

For example, weighted_moment(4) returns {(2, 2): Rational(1, 9)}, meaning
	(delta_ab delta_cd + delta_ac delta_bd + delta_ad delta_bc) / 9.

The empty dictionary represents zero. {(): 1} represents the scalar one.
delta_products(split) expands a group using zero-based index positions:
	((0, 1), (2, 3)) represents delta_ab delta_cd.
"""

from itertools import combinations

from sympy import Matrix, Rational

from sympy import latex

# ---------------------------------------------------------------------------
# Step 2: split the order into at most three positive even integers.
# Descending sizes ensure that each split is generated only once.
# ---------------------------------------------------------------------------
def even_splits(order):
	splits = []

	# This function handles positive even orders only.
	if order <= 0 or order % 2 == 1:
		return splits

	# 1-delta split
	splits.append((order,))
	if order <= 2:
		return splits

	# 2-delta splits: first >= second
	second = 2
	first = order - second
	while first >= second:
		splits.append((first, second))
		second = second + 2
		first = order - second
	if order <= 4:
		return splits

	# 3-delta splits: first >= second >= third
	third = 2
	firstSecond = order - third
	# All three parts must be at least as large as third.
	while firstSecond >= 2 * third:
		second = third
		first = firstSecond - second
		while first >= second:
			splits.append((first, second, third))
			second = second + 2
			first = firstSecond - second
		third = third + 2
		firstSecond = order - third

	return splits

# ---------------------------------------------------------------------------
# Step 3: generate the distinct delta products for one split.
# Indices inside each delta are sorted. Equal-sized deltas are also ordered,
# so exchanging them never generates the same product a second time.
# ---------------------------------------------------------------------------
def delta_products(split):
	products = []
	order = sum(split)
	indices = list(range(order))

	# No deltas: the empty product represents one.
	if len(split) == 0:
		products.append(())
		return products

	# 1-delta products: every index belongs to the same delta.
	if len(split) == 1:
		first = tuple(indices)
		products.append((first,))
		return products

	# 2-delta products.
	if len(split) == 2:
		for first in combinations(indices, split[0]):
			# All remaining indices belong to the second delta.
			second = []
			for index in indices:
				if index not in first:
					second.append(index)
			second = tuple(second)
			# Swapping equally sized deltas repeats the same product.
			# Keep the delta with the smallest index first.
			if split[0] == split[1] and first[0] > second[0]:
				continue
			products.append((first, second))
		return products

	# 3-delta products.
	if len(split) == 3:
		for first in combinations(indices, split[0]):
			# Find the indices available for the other two deltas.
			remaining = []
			for index in indices:
				if index not in first:
					remaining.append(index)

			for second in combinations(remaining, split[1]):
				# Avoid swapping equally sized first and second deltas.
				if split[0] == split[1] and first[0] > second[0]:
					continue
				# All remaining indices belong to the third delta.
				third = []
				for index in remaining:
					if index not in second:
						third.append(index)
				third = tuple(third)
				# Avoid swapping equally sized second and third deltas.
				if split[1] == split[2] and second[0] > third[0]:
					continue
				products.append((first, second, third))
		return products

# ---------------------------------------------------------------------------
# Cartesian evaluation: an extended delta is one exactly when all its
# indices have the same assigned direction. The empty product is one.
# ---------------------------------------------------------------------------
def evaluate_product(product, directions):
	"""Return 1 if every delta in the product equals 1, otherwise 0."""
	for block in product:
		first_index = block[0]
		first_direction = directions[first_index]
		# Every index in this delta must have the same direction.
		for index in block:
			direction = directions[index]
			if direction != first_direction:
				# This delta is zero, so the entire product is zero.
				return 0
	# Every delta is one, so their product is one.
	# An empty product also gives one.
	return 1

# ---------------------------------------------------------------------------
# Main algorithm: construct the weighted moment for the requested order.
# ---------------------------------------------------------------------------
def weighted_moment(order):
	#Return the exact coefficients of the symmetrized delta sums.

	# Step 1: the zeroth moment is one; all odd moments vanish.
	if order == 0:
		return {(): Rational(1)}
	# if the order is odd, result is zero.
	if order % 2 == 1:
		return {}

	# Steps 2-3: build the splits and their symmetrized delta sums.
	splits = even_splits(order)
	products = [tuple(delta_products(split)) for split in splits]

	# Step 4: associate one unknown coefficient with each delta sum.
	# Instead of naming the unknowns, give each one a column in the matrix.
	rows = []
	rhs = []

	# Step 5: obtain one Cartesian equation for each unknown coefficient.
	for group in products:
		# Choose its first product and assign distinct directions to its
		# deltas: 0 receives x, 1 receives y, 2 receives z.
		representative = group[0]
		directions = [None] * order
		for axis, block in enumerate(representative):
			for index in block:
				directions[index] = axis

		# Apply this assignment to EVERY delta sum. Each matrix entry counts
		# how many of that sum's products evaluate to one.
		rows.append([
			sum(evaluate_product(product, directions) for product in other)
			for other in products
		])

		# Every assigned direction occurs a positive even number of times.
		# One, two, or three distinct directions give 1/3, 1/9, or 1/27.
		rhs.append(Rational(1, 3 ** len(representative)))

	# Solve exactly, and retain only the groups with nonzero coefficients.
	coefficients = Matrix(rows).LUsolve(Matrix(rhs))
	return {
		split: coefficient
		for split, coefficient in zip(splits, coefficients)
		if coefficient != 0
	}

def check_cartesian(result, order=None):
	"""Check every Cartesian component against the direct D3Q27 sum."""

	from itertools import product as cartesian_product
	from sympy import Rational

	# Determine the order from one of the splits.
	if order is None:
		for split in result:
			order = sum(split)
			break

	if order is None:
		raise ValueError(
			"For an empty dictionary, provide the order explicitly."
		)

	if isinstance(order, bool) or not isinstance(order, int) or order < 0:
		raise ValueError("order must be a nonnegative integer.")

	for split in result:
		if sum(split) != order:
			raise ValueError(
				"A split has a different order from the requested check."
			)

	# Generate the delta products once, before checking the components.
	products_by_split = {}

	for split in result:
		products_by_split[split] = list(delta_products(split))

	# Build the actual D3Q27 velocities and weights.
	# Each velocity component is -1, 0, or 1.
	# Its weight is the product of the three one-dimensional weights.
	axis_weights = {
		-1: Rational(1, 6),
		 0: Rational(2, 3),
		 1: Rational(1, 6)
	}

	velocities = []
	weights = []

	for velocity in cartesian_product((-1, 0, 1), repeat=3):
		weight = Rational(1)

		for component in velocity:
			weight = weight * axis_weights[component]

		velocities.append(velocity)
		weights.append(weight)

	# Prepare the progress bar.
	total = 3 ** order
	completed = 0
	bar_width = 30

	# Limit screen updates so that printing does not slow down the check.
	update_every = max(1, total // 1000)

	print(
		"[" + "-" * bar_width + "] 0/" + str(total),
		end="",
		flush=True
	)

	# Visit every assignment of x, y, z to the free indices.
	# Directions 0, 1, 2 represent x, y, z.
	for directions in cartesian_product((0, 1, 2), repeat=order):

		# Evaluate the expression constructed from extended deltas.
		expression_value = Rational(0)

		for split in result:
			surviving_products = 0

			for delta_product in products_by_split[split]:
				surviving_products = surviving_products + evaluate_product(
					delta_product, directions
				)

			expression_value = (
				expression_value + result[split] * surviving_products
			)

		# Independently evaluate sum_i w_i c_ij c_ik ...
		# directly from all 27 velocities and their weights.
		explicit_value = Rational(0)

		for i in range(len(velocities)):
			velocity_product = 1

			for direction in directions:
				velocity_product = (
					velocity_product * velocities[i][direction]
				)

			explicit_value = (
				explicit_value + weights[i] * velocity_product
			)

		# Stop immediately if the two exact values disagree.
		if expression_value != explicit_value:
			component_name = ""

			for direction in directions:
				component_name = (
					component_name + ("x", "y", "z")[direction]
				)

			print()
			print("CHECK FAILED")
			print("Component:", component_name)
			print("Delta expression:", expression_value)
			print("Direct lattice sum:", explicit_value)
			return False

		# Update the progress bar.
		completed = completed + 1

		if completed % update_every == 0 or completed == total:
			filled = bar_width * completed // total

			bar = (
				"[" + "#" * filled
				+ "-" * (bar_width - filled) + "]"
			)

			print(
				"\r" + bar + " " + str(completed) + "/" + str(total),
				end="",
				flush=True
			)

	print()
	print("CHECK PASSED")
	return True

def print_latex(result, order=None):
    """Print one bracketed delta group per line, using gathered."""

    from sympy import latex

    index_letters = "jklmnopqrstuvwxyzabcdefgh"

    # Determine the order from one of the splits.
    if order is None:
        for split in result:
            order = sum(split)
            break

    if order is None:
        raise ValueError(
            "For an empty dictionary, provide the order explicitly."
        )

    # Build the left side.
    left_side = r"\sum_i w_i"

    for index in range(order):
        label = index_letters[index]
        left_side = left_side + r" c_{i " + label + "}"

    print(r"\begin{equation}")
    print(r"\begin{gathered}")

    first_group = True

    for split in result:
        coefficient = result[split]

        if coefficient == 0:
            continue

        # Build the sum of all delta products belonging to this split.
        products = delta_products(split)
        group = ""
        first_product = True

        for product in products:
            product_text = ""

            for block in product:
                delta_indices = ""

                for index in block:
                    label = index_letters[index]
                    delta_indices = delta_indices + label

                product_text = (
                    product_text + r"\delta_{" + delta_indices + "} "
                )

            # The empty product represents one.
            if len(product) == 0:
                product_text = "1"

            if first_product:
                group = product_text.strip()
                first_product = False
            else:
                group = group + " + " + product_text.strip()

        # Write the sign and coefficient once for the entire group.
        if coefficient < 0:
            term = "- "
        elif first_group:
            term = ""
        else:
            term = "+ "

        magnitude = abs(coefficient)

        if magnitude != 1:
            term = term + latex(magnitude) + " "

        term = term + r"\left( " + group + r" \right)"

        # Insert a line break only between complete groups.
        if first_group:
            print(left_side + " = " + term)
            first_group = False
        else:
            print(r"\\")
            print(term)

    if first_group:
        print(left_side + " = 0")

    print(r"\end{gathered}")
    print(r"\end{equation}")

if __name__ == "__main__":
	order = 6
	result = weighted_moment(order)
	check_cartesian(result)
	print(f"Order {order}: {len(result)} nonzero delta groups")
	if not result:
		print("Result: 0")
	else:
		total = 0
		for split, coefficient in result.items():
			count = sum(1 for _ in delta_products(split))
			total += count
			label = " + ".join(map(str, split)) if split else "scalar"
			print(f"  {label}: coefficient {coefficient}; {count} products")
		print(f"Expanded result: {total} products")
	if order < 10:
		print_latex(result)
