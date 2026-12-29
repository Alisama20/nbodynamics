"""Gravity of many bodies with a tree of cells."""

from __future__ import annotations

from functools import lru_cache
from itertools import product
from typing import NamedTuple

import numpy as np

from nbodynamics.forces import Array, Indices, Result

__all__ = ["add_gravity"]

LEAF = 10  # bodies in the smallest cells, at most
# Pairs of cells, and pairs of bodies, of each block. They fit in the cache.
CELLS = 2048
BODIES = 2**15


class Terms(NamedTuple):
    """Terms of a series in three variables up to some order.

    Attributes
    ----------
    powers
        Power of each variable in each term.
    products
        Trios of terms, where the powers of the third one are the sum of the other two.
    raised
        For each term and variable, the place of the term with one more in that power, or -1.
    """

    powers: list[tuple[int, ...]]
    products: list[tuple[int, int, int]]
    raised: list[tuple[int, int, int]]


@lru_cache
def series(order: int) -> Terms:
    """List the terms up to an order, from the lowest one."""
    powers = sorted((p for p in product(range(order + 1), repeat=3) if sum(p) <= order), key=sum)
    place = {power: k for k, power in enumerate(powers)}
    products = []
    for a, one in enumerate(powers):
        for b, other in enumerate(powers):
            total = place.get((one[0] + other[0], one[1] + other[1], one[2] + other[2]))
            if total is not None:
                products.append((a, b, total))
    raised = [
        (
            place.get((x + 1, y, z), -1),
            place.get((x, y + 1, z), -1),
            place.get((x, y, z + 1), -1),
        )
        for x, y, z in powers
    ]
    return Terms(powers, products, raised)


def monomials(offsets: Array, order: int) -> Array:
    """Products of powers of three coordinates over the factorials, one row per term."""
    terms = series(order)
    values = np.empty((len(terms.powers), len(offsets)))
    values[0] = 1.0
    for k, power in enumerate(terms.powers):
        for axis in range(3):
            up = terms.raised[k][axis]
            if up >= 0 and not any(power[axis + 1 :]):
                values[up] = values[k] * offsets[:, axis] / (power[axis] + 1)
    return values


def derivatives(offsets: Array, softening: float, order: int) -> Array:
    r"""Compute the derivatives of :math:`1/\sqrt{r^2 + b^2}` (McMurchie and Davidson, 1978)."""
    terms = series(order)
    inverse = 1 / (np.einsum("pk,pk->p", offsets, offsets) + softening**2)
    radial = [np.sqrt(inverse)]
    for k in range(order):
        radial.append(-(2 * k + 1) * radial[-1] * inverse)
    x = offsets.T
    level = np.empty((1, len(offsets)))
    level[0] = radial[order]
    for size in range(1, order + 1):
        # From the terms up to size - 1 of one radial function, those up to size of the last one.
        count = (size + 1) * (size + 2) * (size + 3) // 6
        following = np.empty((count, len(offsets)))
        following[0] = radial[order - size]
        for k, power in enumerate(terms.powers[: len(level)]):
            for axis in range(3):
                up = terms.raised[k][axis]
                if not any(power[axis + 1 :]):
                    following[up] = x[axis] * level[k]
                    if power[axis]:
                        lower = list(power)
                        lower[axis] -= 1
                        following[up] += power[axis] * level[terms.powers.index(tuple(lower))]
        level = following
    return level


class Tree:
    """Cells that are cut in two halves with the same number of bodies, along the longest side.

    The children of the cell ``k`` are ``2 k + 1`` and ``2 k + 2``.
    """

    def __init__(self, positions: Array, masses: Array, order: int) -> None:
        count = len(positions)
        self.depth = max(0, int(np.ceil(np.log2(count / LEAF))))
        self.order = order
        self.sorting = np.arange(count)
        starts, sizes = [np.zeros(1, dtype=np.intp)], [np.array([count])]
        points = positions
        for _ in range(self.depth):
            start, size = starts[-1], sizes[-1]
            cell = np.repeat(np.arange(len(start)), size)
            low = np.minimum.reduceat(points, start)
            side = np.maximum.reduceat(points, start) - low
            axis = side.argmax(axis=1)
            each = np.arange(len(start))
            low, side = low[each, axis], np.maximum(side[each, axis], 1e-300)
            along = points[np.arange(count), axis[cell]]
            key = np.argsort(cell + 0.5 * (along - low[cell]) / side[cell], kind="stable")
            self.sorting, points = self.sorting[key], points[key]
            half = np.stack([(size + 1) // 2, size // 2], axis=1)
            starts.append((start[:, None] + np.stack([0 * size, half[:, 0]], axis=1)).ravel())
            sizes.append(half.ravel())
        self.start, self.size = np.concatenate(starts), np.concatenate(sizes)
        self.leaves = 2**self.depth - 1  # place of the first one
        self.points, self.masses = points, masses[self.sorting]
        self.centre = np.empty((len(self.start), 3))
        self.radius = np.empty(len(self.start))
        for start, size, first in zip(starts, sizes, self._firsts(), strict=True):
            total = np.add.reduceat(self.masses, start)
            weighted = np.add.reduceat(self.masses[:, None] * points, start)
            middle = weighted / total[:, None]
            offsets = points - np.repeat(middle, size, axis=0)
            squares = np.einsum("pk,pk->p", offsets, offsets)
            where = slice(first, first + len(start))
            self.centre[where] = middle
            self.radius[where] = np.sqrt(np.maximum.reduceat(squares, start))
        self.moments = self._add_moments()

    def _firsts(self) -> list[int]:
        return [2**level - 1 for level in range(self.depth + 1)]

    def _add_moments(self) -> Array:
        terms = series(self.order)
        moments = np.empty((len(terms.powers), len(self.start)))
        leaves = slice(self.leaves, None)
        values = self.masses * monomials(self._from_leaf(), self.order)
        moments[:, leaves] = np.add.reduceat(values, self.start[leaves], axis=1)
        for first in reversed(self._firsts()[:-1]):
            parents = np.arange(first, 2 * first + 1)
            total = np.zeros((len(terms.powers), len(parents)))
            for child in (2 * parents + 1, 2 * parents + 2):
                shift = monomials(self.centre[child] - self.centre[parents], self.order)
                own = moments[:, child]
                for a, b, both in terms.products:
                    total[both] += own[a] * shift[b]
            moments[:, parents] = total
        return moments

    def _from_leaf(self) -> Array:
        leaves = slice(self.leaves, None)
        return np.asarray(self.points - np.repeat(self.centre[leaves], self.size[leaves], axis=0))

    def pairs(self, opening: float) -> tuple[Indices, Indices, Indices, Indices]:
        """Find the pairs of cells that are far away, and the pairs of leaves that are not.

        Two cells are far away if the sum of their radii is less than the distance times an
        opening. It is larger for the light cells, whose error is small, as Dehnen (2002) does.
        Each pair appears once.
        """
        grid = np.linspace(0.01, 0.99, 500)
        error = (self.order + 2) * np.log(grid) - 2 * np.log(1 - grid)
        share = self.moments[0] / self.moments[0, 0]
        allowed = np.interp(np.log(opening), np.log(grid), error) - np.log(share) / 3
        reach = self.radius / np.interp(allowed, error, grid)
        far, near = [], []
        one = other = np.zeros(1, dtype=np.intp)
        while len(one):
            offsets = self.centre[one] - self.centre[other]
            distance = np.sqrt(np.einsum("pk,pk->p", offsets, offsets))
            apart = reach[one] + reach[other] < distance
            far.append((one[apart], other[apart]))
            one, other = one[~apart], other[~apart]
            whole = (one >= self.leaves) & (other >= self.leaves)
            near.append((one[whole], other[whole]))
            one, other = one[~whole], other[~whole]
            same = one == other
            a, b = one[~same], other[~same]
            # The largest of the two is cut, unless it is a leaf.
            swap = (b < self.leaves) & ((a >= self.leaves) | (self.radius[b] > self.radius[a]))
            a, b = np.where(swap, b, a), np.where(swap, a, b)
            left, right = 2 * one[same] + 1, 2 * one[same] + 2
            one = np.concatenate([2 * a + 1, 2 * a + 2, left, right, left])
            other = np.concatenate([b, b, left, right, right])
        return (
            np.concatenate([a for a, _ in far]),
            np.concatenate([b for _, b in far]),
            np.concatenate([a for a, _ in near]) - self.leaves,
            np.concatenate([b for _, b in near]) - self.leaves,
        )

    def far(self, one: Indices, other: Indices, softening: float) -> Array:
        """Series of the potential around each cell, from the pairs that are far away."""
        terms = series(self.order)
        sign = np.array([(-1.0) ** sum(power) for power in terms.powers])[:, None]
        # There is no dipole around the centre of mass.
        useful = [(n, m, both) for n, m, both in terms.products if not 1 <= m <= 3]
        fields = np.zeros((len(terms.powers), len(self.start)))
        for start in range(0, len(one), CELLS):
            a, b = one[start : start + CELLS], other[start : start + CELLS]
            wave = derivatives(self.centre[a] - self.centre[b], softening, self.order)
            from_a, from_b = self.moments[:, a], sign * self.moments[:, b]
            to_a, to_b = np.zeros_like(wave), np.zeros_like(wave)
            part = np.empty(len(a))
            for n, m, both in useful:
                to_a[n] += np.multiply(from_b[m], wave[both], out=part)
                to_b[n] += np.multiply(from_a[m], wave[both], out=part)
            to_b *= sign
            for n, field in enumerate(fields):
                np.add.at(field, a, to_a[n])
                np.add.at(field, b, to_b[n])
        return fields

    def spread(self, fields: Array) -> tuple[Array, Array]:
        """Potential and its slope at each body, from the series around the cells."""
        terms = series(self.order)
        for first in self._firsts()[:-1]:
            parents = np.arange(first, 2 * first + 1)
            for child in (2 * parents + 1, 2 * parents + 2):
                shift = monomials(self.centre[child] - self.centre[parents], self.order)
                own = fields[:, parents]
                moved = np.zeros_like(own)
                for n, m, both in terms.products:
                    moved[n] += own[both] * shift[m]
                fields[:, child] += moved
        shift = monomials(self._from_leaf(), self.order)
        leaf = np.repeat(np.arange(self.leaves, len(self.start)), self.size[self.leaves :])
        own = fields[:, leaf]
        potential = np.einsum("np,np->p", own, shift)
        slope = np.zeros_like(self.points)
        for n, raised in enumerate(terms.raised):
            for axis, up in enumerate(raised):
                if up >= 0:
                    slope[:, axis] += own[up] * shift[n]
        return potential, slope

    def near(self, one: Indices, other: Indices, softening: float) -> Array:
        """Potential and its slope at each body, from the pairs of leaves that are near."""
        size = self.size[self.leaves :]
        count, width = len(size), int(size.max())
        inside = np.arange(width) < size[:, None]
        # The empty places have no mass and are very far.
        points = np.full((3, count, width), 1e100)
        points[:, inside] = self.points.T
        masses = np.zeros((count, width))
        masses[inside] = self.masses
        place = np.arange(count * width).reshape(count, width)
        total = np.zeros((4, count * width))
        rows = max(1, BODIES // width**2)
        for start in range(0, len(one), rows):
            a, b = one[start : start + rows], other[start : start + rows]
            offsets = points[:, a][:, :, :, None] - points[:, b][:, :, None]
            squares = np.einsum("kpij,kpij->pij", offsets, offsets)
            squares += softening**2
            same = np.flatnonzero(a == b)
            squares[same[:, None], np.arange(width), np.arange(width)] = np.inf
            with np.errstate(divide="ignore", invalid="ignore"):  # between empty places
                inverse = 1 / squares
                value = np.sqrt(inverse)
                inverse *= value
                offsets *= inverse
                to_a, to_b = np.empty((2, 4, len(a), width))
                np.einsum("pij,pj->pi", value, masses[b], out=to_a[0])
                np.einsum("kpij,pj->kpi", offsets, -masses[b], out=to_a[1:])
                np.einsum("pij,pi->pj", value, masses[a], out=to_b[0])
                np.einsum("kpij,pi->kpj", offsets, masses[a], out=to_b[1:])
            to_b[:, same] = 0.0  # both sides are the same bodies
            for k, column in enumerate(total):
                np.add.at(column, place[a].ravel(), to_a[k].ravel())
                np.add.at(column, place[b].ravel(), to_b[k].ravel())
        return np.asarray(total[:, inside.ravel()])


def add_gravity(
    positions: Array,
    masses: Array,
    softening: float,
    order: int,
    opening: float,
) -> Result:
    """Add the gravity of all the bodies, for a constant of one."""
    count, ndim = positions.shape
    points = np.zeros((count, 3))
    points[:, :ndim] = positions
    tree = Tree(points, masses, order)
    one, other, first, second = tree.pairs(opening)
    potential, *slopes = tree.near(first, second, softening)
    slope = np.stack(slopes, axis=1)
    if len(one):
        more, extra = tree.spread(tree.far(one, other, softening))
        potential, slope = potential + more, slope + extra
    forces = np.empty_like(positions)
    forces[tree.sorting] = tree.masses[:, None] * slope[:, :ndim]
    return Result(
        forces,
        -float(tree.masses @ potential) / 2,
        float(np.einsum("pk,pk->", tree.points, tree.masses[:, None] * slope)),
    )
