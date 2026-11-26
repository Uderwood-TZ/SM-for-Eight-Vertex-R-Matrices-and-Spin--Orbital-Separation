import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import comb
from pathlib import Path

from sympy import ZZ
from sympy.polys.rings import ring


jacobi_ring, *generators = ring("c1,c2,c3,d1,d2,d3,s1,s2,s3,k", ZZ)
c, d, s, k = generators[:3], generators[3:6], generators[6:9], generators[9]
coefficient_ring, *scalar_generators = ring("s1,s2,s3,k", ZZ)
colors = tuple("".join(bits) for bits in product("01", repeat=3))
orbital_basis = (0b000, 0b011, 0b101, 0b110)
orbital_indices = {state: i for i, state in enumerate(orbital_basis)}
line_pairs = ((0, 1), (0, 2), (1, 2))
incoming_order = ((2, 1), (1, 0), (0, 1))
reverse_order = ((0, 0), (1, 1), (2, 0))


@lru_cache(maxsize=None)
def square_reductions(powers):
    halves = tuple(power // 2 for power in powers)
    square_free = tuple(power % 2 for power in powers)
    replacements = []
    for indices in product(*(range(power + 1) for power in halves)):
        coefficient = (-1) ** sum(indices)
        for power, index in zip(halves, indices):
            coefficient *= comb(power, index)
        increments = tuple(2 * (indices[i] + indices[i + 3]) for i in range(3))
        replacements.append((increments + (2 * sum(indices[3:]),), coefficient))
    return square_free, replacements


def normal_form(polynomial):
    reduced = defaultdict(int)
    for powers, coefficient in polynomial.items():
        parity, replacements = square_reductions(powers[:6])
        a, b, h, n = powers[6:]
        for (i, j, l, m), sign in replacements:
            reduced[parity + (a + i, b + j, h + l, n + m)] += coefficient * sign
    return jacobi_ring.from_dict({powers: value for powers, value in reduced.items() if value})


def local_weights(i, j):
    wi, wj = s[i] ** 2, s[j] ** 2
    modulus = k ** 2
    delta = 1 - modulus * wi * wj
    sine_minus = s[i] * c[j] * d[j] - s[j] * c[i] * d[i]
    sine_plus = s[i] * c[j] * d[j] + s[j] * c[i] * d[i]
    cosine_plus = c[i] * c[j] - s[i] * s[j] * d[i] * d[j]
    cosine_minus = c[i] * c[j] + s[i] * s[j] * d[i] * d[j]
    delta_plus = d[i] * d[j] - modulus * s[i] * s[j] * c[i] * c[j]
    delta_minus = d[i] * d[j] + modulus * s[i] * s[j] * c[i] * c[j]
    qc = 1 - wi - wj + modulus * wi * wj
    qd = 1 - modulus * (wi + wj) + modulus * wi * wj
    original = (
        (delta * cosine_minus * cosine_plus * delta_plus,
         delta * delta_minus * cosine_plus * delta_plus,
         sine_minus * delta_minus * cosine_plus * delta_plus,
         k * cosine_minus * sine_minus * cosine_plus * delta_plus),
        (sine_minus * delta ** 2 * cosine_plus, sine_minus * delta ** 2 * delta_plus,
         sine_minus * delta * sine_plus * delta_plus,
         k * sine_minus * delta * sine_plus * cosine_plus),
    )
    compact = (
        (delta * qc * delta_plus, delta * qd * cosine_plus,
         sine_minus * qd * cosine_plus, k * qc * sine_minus * delta_plus),
        (sine_minus * delta * cosine_plus, sine_minus * delta * delta_plus,
         delta * (wi - wj) * delta_plus, k * delta * (wi - wj) * cosine_plus),
    )
    numerator = (wi - wj) * delta
    denominator = qc * qd
    originals = tuple(weight for color in original for weight in color)
    replacements = tuple(weight for color in compact for weight in color)
    checks = [raw - delta * reduced for raw, reduced in zip(originals, replacements)]
    checks.extend((
        sine_minus * sine_plus * delta ** 2 - delta ** 2 * numerator,
        cosine_minus * delta_minus * cosine_plus * delta_plus - delta ** 2 * denominator,
    ))
    if any(normal_form(check) for check in checks):
        raise ArithmeticError(f"Jacobi numerator reduction failed on pair {i + 1},{j + 1}")
    return tuple(tuple(map(normal_form, color)) for color in compact), numerator, denominator


def path_matrix(word, order, weights):
    matrix = [[jacobi_ring.zero for _ in orbital_basis] for _ in orbital_basis]
    for flips in product((0, 1), repeat=3):
        for column, initial in enumerate(orbital_basis):
            state, amplitude = initial, jacobi_ring.one
            for (line_pair, bond), flip in zip(order, flips):
                first = (state >> (2 - bond)) & 1
                second = (state >> (1 - bond)) & 1
                color = int(word[line_pair])
                equal = first == second
                weight_index = (3 if equal else 2) if flip else (0 if equal else 1)
                weight = weights[line_pair][color][weight_index]
                sign = -1 if color and first == 0 else 1
                amplitude = normal_form(amplitude * weight) * sign
                if flip:
                    state ^= 0b11 << (1 - bond)
            matrix[orbital_indices[state]][column] += amplitude
    return matrix


def reordering_rules(numerators, denominators):
    nx, ny, nz = numerators
    qx, qy, qz = denominators
    lam = 1 - k ** 2
    one = jacobi_ring.one
    rules = {word: (one, ((word, one),)) for word in ("000", "011", "101", "110")}
    rules.update({
        "001": (ny * qz, (("010", nz * qy), ("100", lam * nz * ny), ("111", qy * qz))),
        "010": (one, (("001", one), ("100", one), ("111", lam))),
        "100": (qx * ny, (("001", -lam * nx * ny), ("010", nx * qy), ("111", -qx * qy))),
        "111": (qx * qz, (("001", nx * qz), ("010", -lam * nx * nz), ("100", -nz * qx))),
    })
    return rules


def coefficient_blocks(polynomial):
    blocks = defaultdict(dict)
    for powers, coefficient in polynomial.items():
        blocks[powers[:6]][powers[6:]] = coefficient
    return {parity: coefficient_ring.from_dict(block) for parity, block in blocks.items()}


@lru_cache(maxsize=None)
def factor_coefficient(polynomial):
    common = tuple(min(powers[i] for powers in polynomial) for i in range(4))
    primitive = coefficient_ring.from_dict({
        tuple(power - shift for power, shift in zip(powers, common)): value
        for powers, value in polynomial.items()
    })
    if all(all(power % 2 == 0 for power in powers) for powers in primitive):
        even_polynomial = coefficient_ring.from_dict({
            tuple(power // 2 for power in powers): value for powers, value in primitive.items()
        })
        content, factors = even_polynomial.factor_list()
        factors = [
            (coefficient_ring.from_dict({
                tuple(2 * power for power in powers): value for powers, value in factor.items()
            }), exponent)
            for factor, exponent in factors
        ]
    else:
        content, factors = primitive.factor_list()
    exposed_powers = [(symbol, power) for symbol, power in zip(scalar_generators, common) if power]
    return int(content), tuple(exposed_powers + list(factors))


def reconstruct(factorization):
    content, factors = factorization
    polynomial = coefficient_ring(content)
    for factor, exponent in factors:
        polynomial *= factor ** exponent
    return polynomial


def verify_coefficients():
    weights, numerators, denominators = zip(*(local_weights(*pair) for pair in line_pairs))
    incoming = {word: path_matrix(word, incoming_order, weights) for word in colors}
    reverse = {word: path_matrix(word, reverse_order, weights) for word in colors}
    entries = {}
    for word, (multiplier, right_terms) in reordering_rules(numerators, denominators).items():
        scalar_multiplier = coefficient_blocks(multiplier)[(0,) * 6]
        for row, column in product(range(4), repeat=2):
            address = (word, row + 1, column + 1)
            polynomial_left = incoming[word][row][column]
            polynomial_right = sum(
                (weight * reverse[key][row][column] for key, weight in right_terms),
                jacobi_ring.zero,
            )
            left = coefficient_blocks(polynomial_left)
            right = coefficient_blocks(polynomial_right)
            if left.keys() != right.keys():
                raise ArithmeticError(f"Different square-free monomials at {address}")
            pairs = []
            for parity, coefficient_left in sorted(left.items()):
                coefficient_right, remainder = right[parity].div(scalar_multiplier)
                if remainder or coefficient_left != coefficient_right:
                    raise ArithmeticError(f"Nonzero coefficient at {address}, degrees {parity}")
                first = factor_coefficient(coefficient_left)
                second = factor_coefficient(coefficient_right)
                if reconstruct(first) != coefficient_left or reconstruct(second) * scalar_multiplier != right[parity]:
                    raise ArithmeticError(f"Factor verification failed at {address}, degrees {parity}")
                pairs.append((parity, first, second))
            entries[address] = pairs
    return entries


def power_tex(variable, exponent):
    if exponent == 0:
        return ""
    if exponent == 1:
        return variable
    return f"{variable}^{{{exponent}}}"


def polynomial_terms(polynomial):
    even = all(all(exponent % 2 == 0 for exponent in powers) for powers in polynomial)
    variables = (r"w_1", r"w_2", r"w_3", "m") if even else (r"s_1", r"s_2", r"s_3", "k")
    for powers, value in sorted(polynomial.items(), reverse=True):
        exponents = tuple(power // 2 if even else power for power in powers)
        monomial = "".join(power_tex(variable, exponent) for variable, exponent in zip(variables, exponents))
        multiple = "" if monomial and abs(value) == 1 else str(abs(value))
        yield value < 0, multiple + monomial


def signed_terms(terms, first_row):
    written = []
    for index, (negative, text) in enumerate(terms):
        sign = "-" if negative else "" if first_row and index == 0 else "+"
        written.append(sign + text)
    return " ".join(written)


def aligned_display(rows):
    return "\n".join((r"\begin{equation*}", r"\begin{aligned}",
                      "\\\\\n".join(rows), r"\end{aligned}", r"\end{equation*}"))


def factor_catalogue(entries):
    factors = {
        factor for pairs in entries.values() for _, first, second in pairs
        for _, factorization in (first, second) for factor, _ in factorization
    }
    symbols = {}
    definitions = []
    inline = {r"s_1", r"s_2", r"s_3", "k", r"w_1", r"w_2", r"w_3", "m"}
    for factor in sorted(factors, key=lambda polynomial: (len(polynomial), str(polynomial))):
        terms = list(polynomial_terms(factor))
        if len(terms) == 1 and not terms[0][0] and terms[0][1] in inline:
            symbols[factor] = terms[0][1]
            continue
        name = rf"\mathfrak F_{{{len(definitions) + 1}}}"
        symbols[factor] = name
        rows = [
            (name + "&=" if start == 0 else r"&\quad ") + signed_terms(terms[start:start + 4], start == 0)
            for start in range(0, len(terms), 4)
        ]
        definitions.append(aligned_display(rows))
    return symbols, definitions


def factor_product(factorization, catalogue):
    content, factors = factorization
    number = "" if abs(content) == 1 and factors else str(abs(content))
    return number + "".join(power_tex(catalogue[factor], exponent) for factor, exponent in factors)


def latex_document(entries):
    catalogue, definitions = factor_catalogue(entries)
    count = sum(map(len, entries.values()))
    yield r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=21mm]{geometry}
\usepackage{amsmath,amssymb}
\allowdisplaybreaks[1]
\title{Verification of the Reusable Polynomial Factors}
\author{}
\date{}
\begin{document}
\maketitle

Write \(s_i=\operatorname{sn} u_i\), \(c_i=\operatorname{cn} u_i\),
\(d_i=\operatorname{dn} u_i\), \(m=k^2\), and \(w_i=s_i^2\).
We reduce every coefficient by \(c_i^2=1-w_i\) and \(d_i^2=1-mw_i\).
We multiply the incoming and reverse words separately in the orbital
order \(000,011,101,110\). For each square-free monomial in \(c_i,d_i\),
we divide the reverse coefficient by the corresponding scalar clearing
factor and verify zero remainder. Expanding the displayed factorizations
recovers the two independently calculated coefficients.
Complementing all three orbital bits multiplies each word by
\((-1)^{|\alpha|}\), so the displayed cancellations also give the odd orbital block.

For a line pair \(ij\), define the scalar clearing factors by
\begin{equation*}
\begin{aligned}
\bar n_{ij}&=(w_i-w_j)(1-mw_iw_j),\\
\bar q_{ij}&=(1-w_i-w_j+mw_iw_j)(1-m(w_i+w_j)+mw_iw_j).
\end{aligned}
\end{equation*}
The incoming multipliers \(D^\alpha\) for colours \(001,100,111\) are
\(\bar n_{13}\bar q_{23}\), \(\bar q_{12}\bar n_{13}\) and
\(\bar q_{12}\bar q_{23}\), respectively. The others equal \(1\).
The residual \(\mathfrak R^\alpha\) below is the cleared difference
divided by \(D^\alpha\). The exact cleared identity follows by multiplying
back by \(D^\alpha\).
"""
    yield rf"We obtain \({len(definitions)}\) polynomial factors and \({count}\) coefficient pairs for the \({len(entries)}\) independent entries."
    yield r"\section*{Reusable polynomial factors}"
    yield from definitions
    yield r"\section*{Entrywise cancellations}"
    for word in colors:
        yield rf"The \( {word} \) colour row gives the following differences."
        for row in range(1, 5):
            rows = []
            for column in range(1, 5):
                matrix_entry = rf"\mathfrak R^{{{word}}}_{{{row}{column}}}"
                for index, (parity, first, second) in enumerate(entries[(word, row, column)]):
                    monomial = "".join(variable for variable, power in zip(
                        (r"c_1", r"c_2", r"c_3", r"d_1", r"d_2", r"d_3"), parity
                    ) if power)
                    if first[0] < 0:
                        sign = "-"
                    else:
                        sign = "" if index == 0 else "+"
                    prefix = matrix_entry + "&=" if index == 0 else r"&\quad "
                    left = factor_product(first, catalogue)
                    right = factor_product(second, catalogue)
                    rows.append(prefix + sign + monomial + rf"\bigl({left}-{right}\bigr)")
                if not entries[(word, row, column)]:
                    rows.append(matrix_entry + "&=0")
                rows[-1] += "."
            yield aligned_display(rows)
    yield r"\end{document}"


def main():
    default_output = Path(__file__).resolve().with_name("verification.txt")
    parser = argparse.ArgumentParser(description="Verify and save the polynomial factors and cancellations as LaTeX.")
    parser.add_argument("--output", type=Path, default=default_output, metavar="FILE",
                        help="Write UTF-8 LaTeX to FILE (default: verification.txt beside the script).")
    arguments = parser.parse_args()
    document = "\n\n".join(latex_document(verify_coefficients())) + "\n"
    arguments.output.write_text(document, encoding="utf-8")
    print(f"Saved LaTeX to {arguments.output.resolve()}")


if __name__ == "__main__":
    main()
