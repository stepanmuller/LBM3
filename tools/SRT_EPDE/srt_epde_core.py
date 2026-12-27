"""SRT EPDE, Steps 1--7, with derivatives that retain their arguments.

Run this file beside evaluate_feq_sum.py and d3q27_lattice_sums.py.
Change R below to select the expansion order. Importing the file defines
the functions without running the derivation; run_epde() performs it.

Derivative(expression, time_count=1, spatial_indices=[-j]) represents
partial_t partial_j(expression). Products inside it remain products.
expand_derivatives(expression) explicitly applies linearity and Leibniz.
No time-elimination rules (Step 8) are imposed here.
"""

R = 3

from hashlib import sha256
from functools import lru_cache

from sympy import (
    Add, Basic, Integer, Mul, Pow, S, Symbol, Tuple, binomial, cancel, factorial,
    latex, srepr, sympify,
)
from sympy.combinatorics.tensor_can import bsgs_direct_product
from sympy.tensor.tensor import (
    Tensor, TensorHead, TensorIndex, TensorIndexType, TensorSymmetry,
    TensAdd, TensExpr, TensMul, canon_bp,
)
import evaluate_feq_sum as equilibrium_moments

space = TensorIndexType("Space", dim=3, metric_symmetry=1)
c = TensorHead("c", [space])
epsilon = Symbol("epsilon")
Delta_x_0 = Symbol("Delta_x_0")
Delta_t_0 = Symbol("Delta_t_0")
tau = Symbol("tau")
nu = Symbol("nu")
rho_reference = Symbol("rho_reference")

# Coordinates remain physical in every step. These first fields are lattice
# quantities: stars belong to their LaTeX labels, not their Python names.
rho = Symbol("rho")
rho_u = TensorHead("rho_u", [space])
rho_uu = TensorHead("rho_uu", [space, space],
                    TensorSymmetry.fully_symmetric(2))
rho_physical = Symbol("rho_physical")
rho_u_physical = TensorHead("rho_u_physical", [space])
rho_uu_physical = TensorHead("rho_uu_physical", [space, space],
                             TensorSymmetry.fully_symmetric(2))
# Available for later nonlinear manipulations; Steps 1--7 keep rho*u together.
u_physical = TensorHead("u_physical", [space])

# Only declared constants are pulled through derivatives. An unknown Symbol
# is treated as a field, rather than silently assumed spatially constant.
constant_symbols = {epsilon, Delta_x_0, Delta_t_0, tau, nu, rho_reference}


# ---------------------------------------------------------------------------
# Derivative representation and basic tensor operations.
# ---------------------------------------------------------------------------
def canonical(expression):
    """Collect tensor terms, rename dummies, and contract ordinary deltas."""
    expression = sympify(expression).expand()
    if isinstance(expression, TensExpr):
        expression = expression.contract_metric(space.metric)
    return canon_bp(expression)


def terms_of(expression):
    """Separate tensor sums and also sums in scalar tensor coefficients."""
    expression = sympify(expression).expand()
    terms = expression.args if isinstance(expression, (Add, TensAdd)) else [expression]
    result = []
    for term in terms:
        if term == 0:
            continue
        if isinstance(term, TensMul) and isinstance(term.coeff, Add):
            for coefficient in term.coeff.args:
                result.append(coefficient * term.nocoeff)
        else:
            result.append(term)
    return result


def factors_of(term):
    # Read the indices from the complete product, after SymPy has renamed
    # any dummy collisions. Do not descend into a derivative's argument.
    if isinstance(term, TensExpr):
        factors = list(Mul.make_args(term.coeff))
        indices = term.get_indices()
        position = 0
        for head in term.components:
            factors.append(head(*indices[position:position + head.rank]))
            position += head.rank
        return factors
    return list(Mul.make_args(term))


def product_of(factors):
    return TensMul(*factors).doit()


def _fresh_factors(term, avoid_indices=(), free_replacements=()):
    """Rename bound indices on individual factors before rebuilding a term.

    Rebuilding too early would let SymPy call them S_0 again and could capture
    an outer derivative also named S_0. Free replacements are simultaneous.
    """
    factors = factors_of(term)
    if not isinstance(term, TensExpr):
        return factors
    occupied = {str(index.name) for index in term.get_indices()}
    occupied.update(str(index.name) for index in avoid_indices)
    occupied.update(str(new.name) for old, new in free_replacements)
    renaming = []
    for number, (first, second) in enumerate(term.dum):
        old = term.get_indices()[first]
        name = "inside" + str(number)
        while name in occupied:
            name += "_"
        occupied.add(name)
        fresh = TensorIndex(name, space)
        renaming.append((old, fresh if old.is_up else -fresh))
    renaming.extend(free_replacements)
    renamed = []
    for factor in factors:
        if isinstance(factor, Tensor):
            slots = []
            for index in factor.get_indices():
                replacement = index
                for old, new in renaming:
                    if index.name == old.name:
                        replacement = new if index.is_up == old.is_up else -new
                        break
                slots.append(replacement)
            # Do not call head(*slots) here: its automatic .doit() would
            # immediately rename a contraction within this factor to S_0.
            factor = Tensor(factor.component, slots)
        renamed.append(factor)
    return renamed


def is_constant(expression):
    if isinstance(expression, (Add, TensAdd)):
        return all(is_constant(term) for term in expression.args)
    if isinstance(expression, Tensor):
        head = expression.component
        name = head.name
        return (head in (c, space.metric, space.delta)
                or (name.startswith("delta") and name[5:].isdigit()))
    if isinstance(expression, TensExpr):
        return all(is_constant(factor) for factor in factors_of(expression))
    return expression.free_symbols <= constant_symbols


class DerivativeHead(TensorHead):
    """A native tensor head carrying its complete, unevaluated argument.

    Its slots are: argument free indices, followed by derivative indices.
    The argument is stored with placeholder free indices. Actual slots live
    on the Tensor instance, so canon_bp can rename/contract them safely.
    Metadata is part of SymPy's immutable args: no external definition table
    is needed to recover an argument after substitution, copying or pickling.
    """

    def __new__(cls, name, index_types, symmetry, comm, argument,
                time_count, argument_rank):
        return Basic.__new__(cls, Symbol(str(name)), Tuple(*index_types),
                             symmetry, sympify(comm), sympify(argument),
                             sympify(time_count), sympify(argument_rank))

    @property
    def argument(self):
        return self.args[4]

    @property
    def time_count(self):
        return int(self.args[5])

    @property
    def argument_rank(self):
        return int(self.args[6])


def _placeholder(number):
    return TensorIndex("argument" + str(number), space)


def derivative_parts(tensor):
    """Return (actual argument, time count, spatial derivative indices)."""
    head = tensor.component
    if not isinstance(head, DerivativeHead):
        raise TypeError("Expected a scoped derivative tensor.")
    slots = tensor.get_indices()
    argument = head.argument
    if isinstance(argument, TensExpr):
        # An internal contraction must not capture an index of the surrounding
        # equation when placeholders are replaced by the actual free slots.
        replacements = []
        for number in range(head.argument_rank):
            replacements.append((_placeholder(number), slots[number]))
        argument = TensAdd(*(product_of(_fresh_factors(term, slots, replacements))
                             for term in terms_of(argument)))
    return argument, head.time_count, slots[head.argument_rank:]


@lru_cache(maxsize=None)
def _derivative_head(argument, time_count, space_count, argument_rank):
    # Inherit a single field's symmetries; commuting spatial derivatives
    # form a separate symmetric group. No field slot is exchanged with a
    # derivative slot (a velocity component is not a derivative direction).
    argument_symmetry = TensorSymmetry.no_symmetry(argument_rank)
    if isinstance(argument, Tensor) and not argument.dum:
        argument_symmetry = argument.component.symmetry
    derivative_symmetry = TensorSymmetry.fully_symmetric(space_count)
    base, generators = bsgs_direct_product(
        argument_symmetry.base, argument_symmetry.generators,
        derivative_symmetry.base, derivative_symmetry.generators)
    symmetry = TensorSymmetry(base, generators)
    # Stable unique names are only identifiers used by SymPy's tensor sorter.
    # The full argument above, not this digest, stores the meaning.
    identity = srepr(Tuple(argument, time_count, space_count, argument_rank))
    name = "Derivative_" + sha256(identity.encode()).hexdigest()
    return DerivativeHead(name, [space] * (argument_rank + space_count),
                          symmetry, 0, argument, time_count, argument_rank)


def Derivative(expression, time_count=0, spatial_indices=()):
    """Build a scoped derivative, keeping sums/products inside it.

    Spatial indices have the usual tensor variance: use -j for partial_j.
    Constant factors are pulled out and directly nested derivatives merged.
    All fields are assumed smooth, so partial derivatives commute.
    """
    if not isinstance(time_count, (int, Integer)) or time_count < 0:
        raise ValueError("time_count must be a nonnegative integer.")
    time_count = int(time_count)
    spatial_indices = list(spatial_indices)
    for index in spatial_indices:
        if not isinstance(index, TensorIndex) or index.tensor_index_type != space:
            raise ValueError("Use TensorIndex objects from space for derivatives.")
    expression = canonical(expression)
    if time_count == 0 and not spatial_indices:
        return expression
    if expression == 0 or is_constant(expression):
        return S.Zero

    if not isinstance(expression, (Add, TensAdd)):
        constants, fields = [], []
        for factor in _fresh_factors(expression, spatial_indices):
            (constants if is_constant(factor) else fields).append(factor)
        if constants and product_of(constants) != 1:
            return product_of(constants) * Derivative(
                product_of(fields), time_count, spatial_indices)
    if isinstance(expression, Tensor) and isinstance(expression.component, DerivativeHead):
        fresh = _fresh_factors(expression, spatial_indices)[-1]
        argument, inner_time, inner_space = derivative_parts(fresh)
        return Derivative(argument, time_count + inner_time,
                          list(inner_space) + spatial_indices)

    free = expression.get_free_indices() if isinstance(expression, TensExpr) else []
    # Preserve the native slot order of an atomic field so its declared
    # symmetries carry over. General arguments use a consistent free order.
    if not isinstance(expression, Tensor):
        free = sorted(free, key=lambda index: (str(index.name), index.is_up))
    argument = expression
    if free:
        replacements = [(index, _placeholder(n)) for n, index in enumerate(free)]
        argument = argument.substitute_indices(*replacements)
    argument = canonical(argument)
    head = _derivative_head(argument, time_count, len(spatial_indices), len(free))
    return head(*(list(free) + spatial_indices))


def differentiate(expression, time_count=0, spatial_indices=(), product_rule=False):
    """Differentiate a sum term by term; keep products scoped by default."""
    result = TensAdd(*(Derivative(term, time_count, spatial_indices)
                       for term in terms_of(expression)))
    if product_rule:
        return expand_derivatives(result)
    return canonical(result)


def _differentiate_once(expression, spatial_index=None):
    """One Leibniz step. Used only when expansion is explicitly requested."""
    results = []
    for term in terms_of(expression):
        factors = _fresh_factors(term, [] if spatial_index is None else [spatial_index])
        for position, factor in enumerate(factors):
            if is_constant(factor):
                continue
            if isinstance(factor, Pow):
                base, power = factor.args
                if not is_constant(power):
                    raise ValueError("Variable exponents are not supported.")
                differentiated = power * base**(power - 1) * Derivative(
                    base, int(spatial_index is None),
                    [] if spatial_index is None else [spatial_index])
            else:
                differentiated = Derivative(
                    factor, int(spatial_index is None),
                    [] if spatial_index is None else [spatial_index])
            new_factors = factors.copy()
            new_factors[position] = differentiated
            results.append(product_of(new_factors))
    return canonical(TensAdd(*results))


def expand_derivatives(expression):
    """Apply linearity/product rule recursively, leaving derivatives of fields.

    This is also the normal form used for equality checks. It does not impose
    PDEs, dimension-specific identities, or identities of extended deltas.
    """
    result = []
    for term in terms_of(expression):
        factors = []
        for factor in factors_of(term):
            if isinstance(factor, Tensor) and isinstance(factor.component, DerivativeHead):
                argument, time_count, spatial_indices = derivative_parts(factor)
                argument = expand_derivatives(argument)
                for number in range(time_count):
                    argument = _differentiate_once(argument)
                for index in spatial_indices:
                    argument = _differentiate_once(argument, index)
                factor = argument
            factors.append(factor)
        result.append(product_of(factors))
    return canonical(TensAdd(*result))


def equivalent(first, second):
    """Exact comparison within the declared tensor and differential rules."""
    difference = canonical(expand_derivatives(first) - expand_derivatives(second))
    reduced = []
    for term in terms_of(difference):
        if isinstance(term, TensExpr):
            reduced.append(cancel(term.coeff) * term.nocoeff)
        else:
            reduced.append(cancel(term))
    return canonical(TensAdd(*reduced)) == 0


def replace_fields(expression, replacements):
    """Replace fields even inside derivative arguments, without losing scope.

    Scalar keys map to expressions; TensorHead keys map to callables taking
    their current indices. Derivatives use linearity after the replacement,
    but do not expand products of fields.
    Use this function for field substitutions rather than raw .subs/.xreplace:
    a changed argument needs a newly constructed derivative head and symmetry.
    """
    result = []
    for term in terms_of(expression):
        factors = []
        for factor in factors_of(term):
            if isinstance(factor, Tensor):
                if isinstance(factor.component, DerivativeHead):
                    argument, time_count, indices = derivative_parts(factor)
                    argument = replace_fields(argument, replacements)
                    factor = differentiate(argument, time_count, indices)
                elif factor.component in replacements:
                    factor = replacements[factor.component](*factor.get_indices())
            else:
                scalar_rules = {key: value for key, value in replacements.items()
                                if not isinstance(key, TensorHead)}
                factor = factor.xreplace(scalar_rules)
            factors.append(factor)
        result.append(product_of(factors))
    return canonical(TensAdd(*result))


# ---------------------------------------------------------------------------
# Step 1: Taylor expansion, collected by the total power of epsilon.
# ---------------------------------------------------------------------------
def define_expansion_parts(order):
    global R, f, feq, rho_part, rho_u_part, rho_uu_part
    if not isinstance(order, int) or order < 0:
        raise ValueError("R must be a nonnegative integer.")
    R = order
    f, feq, rho_part, rho_u_part, rho_uu_part = [], [], [], [], []
    for p in range(R + 1):
        f.append(Symbol("f_" + str(p)))
        feq.append(Symbol("feq_" + str(p)))
        rho_part.append(Symbol("rho_" + str(p)))
        rho_u_part.append(TensorHead("rho_u_" + str(p), [space]))
        rho_uu_part.append(TensorHead("rho_uu_" + str(p), [space, space],
                                      TensorSymmetry.fully_symmetric(2)))


def taylor_coefficients():
    coefficients = [S.Zero] * (R + 1)
    for r in range(R + 1):
        for time_count in range(r + 1):
            space_count = r - time_count
            operator_order = 2 * time_count + space_count
            if operator_order > R:
                continue
            factor = binomial(r, time_count) / factorial(r)
            factor *= Delta_t_0**time_count * Delta_x_0**space_count
            velocity_factors, spatial_indices = [], []
            for number in range(space_count):
                j = TensorIndex("j" + str(number), space)
                velocity_factors.append(c(j))
                spatial_indices.append(-j)
            for p in range(R + 1 - operator_order):
                term = factor * product_of(velocity_factors) * Derivative(
                    f[p], time_count, spatial_indices)
                coefficients[p + operator_order] += term
    return [canonical(equation) for equation in coefficients]


# ---------------------------------------------------------------------------
# Step 5: recognize the one distribution in each linear term.
# ---------------------------------------------------------------------------
def distribution_term(term):
    constants, velocities = [], []
    field, time_count, spatial_indices = None, 0, []
    for factor in factors_of(term):
        if isinstance(factor, Tensor) and factor.component == c:
            velocities.append(factor.get_indices()[0])
        elif factor in f or factor in feq:
            if field is not None:
                raise ValueError("Expected only one distribution per term.")
            field = factor
        elif isinstance(factor, Tensor) and isinstance(factor.component, DerivativeHead):
            argument, times, indices = derivative_parts(factor)
            if argument in f or argument in feq:
                if field is not None:
                    raise ValueError("Expected only one distribution per term.")
                field, time_count, spatial_indices = argument, times, indices
            else:
                constants.append(factor)
        else:
            constants.append(factor)
    return product_of(constants), velocities, field, time_count, spatial_indices


def processEquation(equation):
    converted, numberOfChanges = [], 0
    for term in terms_of(equation):
        prefactor, indices, field, times, derivatives = distribution_term(term)
        if field is None:
            converted.append(term)
            continue
        order = f.index(field) if field in f else feq.index(field)
        if len(indices) == 0:
            replacement = rho_part[order]
        elif len(indices) == 1:
            replacement = rho_u_part[order](*indices)
        elif field in f:
            replacement = lowerOrderSubstitutions[order]
            prefactor *= product_of([c(index) for index in indices])
        else:
            converted.append(term)
            continue
        converted.append(prefactor * differentiate(replacement, times, derivatives))
        numberOfChanges += 1
    return canonical(TensAdd(*converted)), numberOfChanges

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


def convert_feq(equation):
    converted = []
    for term in terms_of(equation):
        prefactor, indices, field, times, derivatives = distribution_term(term)
        if field is None:
            converted.append(term)
            continue
        if field not in feq:
            raise ValueError("Eliminate the remaining f terms before convert_feq.")
        order = feq.index(field)
        integrand = equilibrium_moments.f_eq * product_of([c(index) for index in indices])
        moment = equilibrium_moments.evaluate_feq_sum(integrand)
        replacement = equilibrium_coefficient(moment, order)
        converted.append(prefactor * differentiate(replacement, times, derivatives))
    return canonical(TensAdd(*converted))


# ---------------------------------------------------------------------------
# Step 6: epsilon-weighted sum and restoration of the full lattice fields.
# ---------------------------------------------------------------------------
def expansion_orders(expression):
    """Find the orders of macroscopic fields, including inside derivatives."""
    orders = []
    for term in terms_of(expression):
        for factor in factors_of(term):
            if factor in rho_part:
                orders.append(rho_part.index(factor))
            elif isinstance(factor, Tensor):
                head = factor.component
                if isinstance(head, DerivativeHead):
                    orders.extend(expansion_orders(derivative_parts(factor)[0]))
                elif head in rho_u_part:
                    orders.append(rho_u_part.index(head))
                elif head in rho_uu_part:
                    orders.append(rho_uu_part.index(head))
    return orders


def sum_orders(equations):
    maximum_order = len(equations) - 1
    replacements = {}
    for order in range(maximum_order + 1):
        replacements[rho_part[order]] = rho
        replacements[rho_u_part[order]] = rho_u
        replacements[rho_uu_part[order]] = rho_uu
    groups = {}
    for total_order, equation in enumerate(equations):
        for term in terms_of(equation):
            orders = expansion_orders(term)
            if len(orders) != 1:
                raise ValueError("Expected one expansion part per Step 6 term.")
            part_order = orders[0]
            outside_order = total_order - part_order
            if outside_order < 0:
                raise ValueError("Inconsistent epsilon order in Step 6.")
            full_term = replace_fields(term, replacements)
            # Remove only true scalar constants; the scoped derivative is a
            # tensor even for a density time derivative with no free indices.
            scalar = full_term.coeff if isinstance(full_term, TensExpr) else full_term
            body = full_term.nocoeff if isinstance(full_term, TensExpr) else S.One
            if not scalar.free_symbols <= constant_symbols:
                # Undifferentiated density (not present in these residuals).
                if scalar.has(rho):
                    scalar, body = scalar / rho, body * rho
                else:
                    raise ValueError("Unexpected field in a Step 6 coefficient.")
            key = (outside_order, canonical(body))
            if key not in groups:
                groups[key] = [S.Zero] * (maximum_order - outside_order + 1)
            groups[key][part_order] += scalar
    restored = []
    for (outside_order, body), coefficients in groups.items():
        common = cancel(coefficients[0])
        for coefficient in coefficients[1:]:
            if cancel(coefficient - common) != 0:
                raise ValueError("Expansion partners do not match in Step 6.")
        restored.append(epsilon**outside_order * common * body)
    return canonical(TensAdd(*restored))


# ---------------------------------------------------------------------------
# Step 7: physical units, time-term normalization, consistent truncation.
# ---------------------------------------------------------------------------
def convert_to_physical(equation, equation_type):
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
        raise ValueError("Step 7 requires R >= " + str(m) + " for " + equation_type)
    replacements = {
        rho: rho_physical / rho_reference,
        rho_u: lambda *indices: epsilon * Delta_t_0 / (rho_reference * Delta_x_0)
                * rho_u_physical(*indices),
        rho_uu: lambda *indices: epsilon**2 * Delta_t_0**2
                / (rho_reference * Delta_x_0**2) * rho_uu_physical(*indices),
        tau: S.Half + 3 * nu * Delta_t_0 / Delta_x_0**2,
    }
    equation = replace_fields(equation, replacements) / normalization
    kept = []
    for term in terms_of(equation):
        scalar = term.coeff if isinstance(term, TensExpr) else term
        power = scalar.as_powers_dict().get(epsilon, 0)
        if power < remainder_order:
            kept.append(term)
    return canonical(TensAdd(*kept)), remainder_order


# ---------------------------------------------------------------------------
# LaTeX: retain the existing linear-equation layout exactly.
# This view is used ONLY to choose display ordering and dummy-index letters.
# The derivation itself never stores or manipulates derivative-marker products.
# Nonlinear scoped expressions use the recursive printer below instead.
# ---------------------------------------------------------------------------
Dt = Symbol("D_t")                 # presentation only
Dx = TensorHead("D_x", [space])    # presentation only


def _linear_print_view(expression):
    def known_field(argument):
        if isinstance(argument, Symbol):
            return argument in rho_part or argument in (rho, rho_physical)
        if isinstance(argument, Tensor):
            return (argument.component in rho_u_part + rho_uu_part
                    or argument.component in (rho_u, rho_uu, rho_u_physical, rho_uu_physical))
        return False

    results = []
    for term in terms_of(expression):
        factors = []
        field_count = 0
        for factor in factors_of(term):
            if isinstance(factor, Tensor) and isinstance(factor.component, DerivativeHead):
                argument, times, indices = derivative_parts(factor)
                # This display shortcut is valid only for a derivative of
                # one atomic macro field; never flatten a nonlinear scope.
                if not known_field(argument):
                    raise ValueError("Nonlinear derivative needs the scoped printer.")
                factor = argument * Dt**times * product_of([Dx(index) for index in indices])
                field_count += 1
            elif not is_constant(factor):
                if not known_field(factor):
                    raise ValueError("General field needs the scoped printer.")
                field_count += 1
            factors.append(factor)
        if field_count != 1:
            raise ValueError("Nonlinear term needs the scoped printer.")
        results.append(product_of(factors))
    return canonical(TensAdd(*results))

def _print_linear_latex(equation, remainder_order=None):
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


def _scoped_latex(expression, labels=None, reserved_labels=None):
    """Recursive formatter for products/sums inside derivative arguments."""
    symbol_names = {tau: r"\tau^\star", Delta_x_0: r"\Delta x_0",
                    Delta_t_0: r"\Delta t_0", rho_reference: r"\rho_0",
                    rho: r"\rho^\star", rho_physical: r"\rho"}
    for r in range(len(rho_part)):
        symbol_names[rho_part[r]] = r"\rho^{\star (" + str(r) + ")}"
        symbol_names[f[r]] = r"f^{(" + str(r) + ")}"
        symbol_names[feq[r]] = r"f^{eq(" + str(r) + ")}"
    labels = {} if labels is None else labels.copy()
    reserved_labels = set() if reserved_labels is None else set(reserved_labels)

    def label(index):
        key = index if index.is_up else -index
        if key not in labels:
            for letter in "jklmnopqrstuvwxyzabcdefgh":
                if letter not in labels.values() and letter not in reserved_labels:
                    labels[key] = letter
                    break
            else:
                raise ValueError("Not enough index letters for LaTeX.")
        return labels[key]

    if isinstance(expression, TensExpr):
        for index in expression.get_free_indices():
            key = index if index.is_up else -index
            if key not in labels:
                labels[key] = latex(Symbol(str(index.name)))
        for index in expression.get_indices():
            label(index)

    def tensor_text(tensor):
        head = tensor.component
        slots = tensor.get_indices()
        if isinstance(head, DerivativeHead):
            argument, times, indices = derivative_parts(tensor)
            inner_labels = labels.copy()
            # Dummy sums internal to this scope are independent of any
            # surrounding contraction with the same automatically chosen name.
            if isinstance(argument, TensExpr):
                for first, second in argument.dum:
                    index = argument.get_indices()[first]
                    key = index if index.is_up else -index
                    inner_labels.pop(key, None)
            argument_text = _scoped_latex(argument, inner_labels,
                                         reserved_labels | set(labels.values()))
            if isinstance(argument, (Add, TensAdd, Mul, TensMul)):
                argument_text = r"\left[ " + argument_text + r" \right]"
            count = times + len(indices)
            numerator = r"\partial" + ("^{" + str(count) + "}" if count > 1 else "")
            denominator = []
            if times:
                denominator.append(r"\partial t" + ("^{" + str(times) + "}" if times > 1 else ""))
            denominator.extend(r"\partial x_{" + label(index) + "}" for index in indices)
            return (r"\frac{" + numerator + " " + argument_text + "}{"
                    + r"\, ".join(denominator) + "}")
        letters = [label(index) for index in slots]
        if head in rho_u_part or head in rho_uu_part:
            order = (rho_u_part.index(head) if head in rho_u_part else rho_uu_part.index(head))
            body = r"\rho " + " ".join("u_{" + letter + "}" for letter in letters)
            return r"\left(" + body + r"\right)^{\star (" + str(order) + ")}"
        if head in (rho_u, rho_u_physical, rho_uu, rho_uu_physical):
            body = r"\rho " + " ".join("u_{" + letter + "}" for letter in letters)
            return r"\left(" + body + r"\right)" + (r"^\star" if head in (rho_u, rho_uu) else "")
        if head == u_physical:
            return "u_{" + letters[0] + "}"
        if head in (space.metric, space.delta) or head.name.startswith("delta"):
            return r"\delta_{" + " ".join(letters) + "}"
        if head == c:
            return r"c_{i " + letters[0] + "}"
        return latex(Symbol(head.name)) + ("_{" + " ".join(letters) + "}" if letters else "")

    pieces = []
    for term in terms_of(expression):
        scalar = term.coeff if isinstance(term, TensExpr) else term
        sign = "- " if scalar.could_extract_minus_sign() else ("+ " if pieces else "")
        magnitude = -scalar if scalar.could_extract_minus_sign() else scalar
        tensors = [factor for factor in factors_of(term) if isinstance(factor, Tensor)]
        text = " ".join(tensor_text(tensor) for tensor in tensors)
        if magnitude != 1 or not tensors:
            coefficient = latex(magnitude, symbol_names=symbol_names)
            if isinstance(magnitude, Add):
                coefficient = r"\left( " + coefficient + r" \right)"
            text = coefficient + (" " + text if text else "")
        pieces.append(sign + text)
    return " ".join(pieces) if pieces else "0"


def print_latex(equation, remainder_order=None):
    """Same layout as the original printer; also supports nonlinear scopes."""
    equation = canonical(equation)
    try:
        view = _linear_print_view(equation)
    except ValueError:
        view = None
    if view is not None:
        _print_linear_latex(view, remainder_order)
        return
    print(r"\begin{equation}")
    print(r"\begin{gathered}")
    print(_scoped_latex(equation))
    if remainder_order is None:
        print("= 0")
    else:
        print(r"= \mathcal{O}(\epsilon^{" + str(remainder_order) + "})")
    print(r"\end{gathered}")
    print(r"\end{equation}")


def expression_text(expression):
    """Readable console output instead of the derivative's internal name."""
    from sympy.printing.str import StrPrinter

    class ScopedPrinter(StrPrinter):
        def _print_TensAdd(self, expression):
            return " + ".join(self._print(term) for term in expression.args)

        def _print_TensMul(self, expression):
            return "*".join(self._print(factor) for factor in factors_of(expression)
                            if factor != 1)

        def _print_Tensor(self, tensor):
            if isinstance(tensor.component, DerivativeHead):
                argument, times, indices = derivative_parts(tensor)
                return ("Derivative(" + self._print(argument) + ", time_count="
                        + str(times) + ", spatial_indices=" + str(indices) + ")")
            return super()._print_Tensor(tensor)

    return ScopedPrinter().doprint(expression)


# ---------------------------------------------------------------------------
# Run the same seven steps, in the same order as srt_epde_core.py.
# No Step 8 time eliminations or flow-regime assumptions are made.
# ---------------------------------------------------------------------------
def run_epde(order=None, verbose=True):
    global LHSCoefficients, lowerOrderSubstitutions
    global continuityEquations, momentumEquations, q
    global continuityEquationsProcessed, momentumEquationsProcessed
    global continuityEquation, momentumEquation
    global continuityEquationPhysical, momentumEquationPhysical
    global continuityPhysicalRemainderOrder, momentumPhysicalRemainderOrder
    define_expansion_parts(R if order is None else order)

    def show(label, equations):
        if verbose:
            for r, equation in enumerate(equations):
                print(label, ", r =", r, ":")
                print(expression_text(equation))
                print()

    if verbose:
        print("Step 1: Expanding the Taylor series...")
    LHSCoefficients = taylor_coefficients()
    show("Full left side", LHSCoefficients)

    if verbose:
        print("Step 2: Finding lower order substitutions...")
    lowerOrderSubstitutions = []
    for r in range(R + 1):
        lowerOrderSubstitutions.append(canonical(
            feq[r] - tau * (LHSCoefficients[r] - f[r])))
    show("Lower order substitution", lowerOrderSubstitutions)

    if verbose:
        print("Step 3: Forming continuity equations...")
    continuityEquations = []
    for r in range(R + 1):
        continuityEquations.append(canonical(LHSCoefficients[r] - f[r]))
    show("Continuity equation", continuityEquations)

    if verbose:
        print("Step 4: Forming momentum equations...")
    q = TensorIndex("q", space)
    momentumEquations = [canonical(equation * c(q)) for equation in continuityEquations]
    show("Momentum equation", momentumEquations)

    if verbose:
        print("Step 5: Processing moments and converting equilibrium terms...")
    continuityEquationsProcessed = continuityEquations.copy()
    momentumEquationsProcessed = momentumEquations.copy()
    for equations in (continuityEquationsProcessed, momentumEquationsProcessed):
        for r in range(R + 1):
            changes = 1
            while changes:
                equations[r], changes = processEquation(equations[r])
            equations[r] = convert_feq(equations[r])
    show("Processed continuity equation", continuityEquationsProcessed)
    show("Processed momentum equation", momentumEquationsProcessed)
    if verbose:
        for kind, equations in (("Continuity", continuityEquationsProcessed),
                                ("Momentum", momentumEquationsProcessed)):
            for r, equation in enumerate(equations):
                print("%", kind, "equation, r =", r)
                print_latex(equation)
                print()

    if verbose:
        print("Step 6: Summing the equations and restoring full macroscopic quantities...")
    continuityEquation = sum_orders(continuityEquationsProcessed)
    momentumEquation = sum_orders(momentumEquationsProcessed)
    if verbose:
        for kind, equation in (("continuity", continuityEquation), ("momentum", momentumEquation)):
            print("% Combined", kind, "equation (Step 6), R =", R)
            print_latex(equation, R + 1)
            print()

    # Orders below three can still be checked through Step 6. The full physical
    # momentum equation requires a positive remainder after normalization.
    continuityEquationPhysical = momentumEquationPhysical = None
    continuityPhysicalRemainderOrder = momentumPhysicalRemainderOrder = None
    if R >= 3:
        if verbose:
            print("Step 7: Converting to physical units and normalizing the equations...")
        continuityEquationPhysical, continuityPhysicalRemainderOrder = convert_to_physical(
            continuityEquation, "continuity")
        momentumEquationPhysical, momentumPhysicalRemainderOrder = convert_to_physical(
            momentumEquation, "momentum")
        if verbose:
            print("Step 7 finished.\n")
            print("% Physical continuity equation (Step 7), R =", R)
            print_latex(continuityEquationPhysical, continuityPhysicalRemainderOrder)
            print()
            print("% Physical momentum equation (Step 7), R =", R)
            print_latex(momentumEquationPhysical, momentumPhysicalRemainderOrder)
            print()

    # Preserve the familiar variable names, and also return them for testing.
    names = ("LHSCoefficients", "lowerOrderSubstitutions", "continuityEquations",
             "momentumEquations", "continuityEquationsProcessed", "momentumEquationsProcessed",
             "continuityEquation", "momentumEquation", "continuityEquationPhysical",
             "momentumEquationPhysical", "continuityPhysicalRemainderOrder",
             "momentumPhysicalRemainderOrder")
    return {name: globals()[name] for name in names}


define_expansion_parts(R)

if __name__ == "__main__":
    run_epde()
	
