from __future__ import annotations

from enum import Enum
from typing import Union

import numpy as np

from ml4milp_bench.generator.base import GeneratorBase
from ml4milp_bench.utils.type_utils import TASK_TYPE


class CA_TYPE(str, Enum):
    DEFAULT = "default"


class CAGenerator(GeneratorBase):
    def __init__(
        self,
        distribution_type: CA_TYPE = CA_TYPE.DEFAULT,
        precision: Union[np.float32, np.float64] = np.float32,
        seed: int | None = None,
        n_items: int = 100,
        n_bids: int = 500,
        min_value: int = 1,
        max_value: int = 100,
        value_deviation: float = 0.5,
        add_item_prob: float = 0.7,
        max_n_sub_bids: int = 5,
        additivity: float = 0.2,
        budget_factor: float = 1.5,
        resale_factor: float = 0.5,
        integers: bool = False,
        warnings: bool = False,
    ):
        super().__init__(
            task_type=TASK_TYPE.CA,
            distribution_type=distribution_type,
            precision=precision,
            seed=seed,
        )
        self.n_items = n_items
        self.n_bids = n_bids
        self.min_value = min_value
        self.max_value = max_value
        self.value_deviation = value_deviation
        self.add_item_prob = add_item_prob
        self.max_n_sub_bids = max_n_sub_bids
        self.additivity = additivity
        self.budget_factor = budget_factor
        self.resale_factor = resale_factor
        self.integers = integers
        self.warnings = warnings
        self.generate_func_dict = {
            CA_TYPE.DEFAULT: "_generate",
        }

    def _generate(self, file_path, rng) -> None:
        if self.min_value < 0 or self.max_value < self.min_value:
            raise ValueError("Require 0 <= min_value <= max_value")
        if self.add_item_prob < 0 or self.add_item_prob > 1:
            raise ValueError("add_item_prob must be in [0, 1]")

        def choose_next_item(bundle_mask, interests, compats):
            n_items_local = len(interests)
            prob = (1 - bundle_mask) * interests * compats[bundle_mask, :].mean(axis=0)
            prob /= prob.sum()
            return rng.choice(n_items_local, p=prob)

        values = self.min_value + (self.max_value - self.min_value) * rng.rand(self.n_items)

        compats = np.triu(rng.rand(self.n_items, self.n_items), k=1)
        compats = compats + compats.transpose()
        compats = compats / compats.sum(1)

        bids = []
        n_dummy_items = 0

        while len(bids) < self.n_bids:
            private_interests = rng.rand(self.n_items)
            private_values = values + self.max_value * self.value_deviation * (2 * private_interests - 1)

            bidder_bids = {}

            prob = private_interests / private_interests.sum()
            item = rng.choice(self.n_items, p=prob)
            bundle_mask = np.full(self.n_items, 0)
            bundle_mask[item] = 1

            while rng.rand() < self.add_item_prob:
                if bundle_mask.sum() == self.n_items:
                    break
                item = choose_next_item(bundle_mask, private_interests, compats)
                bundle_mask[item] = 1

            bundle = np.nonzero(bundle_mask)[0]

            price = private_values[bundle].sum() + np.power(len(bundle), 1 + self.additivity)
            if self.integers:
                price = int(price)

            if price < 0:
                if self.warnings:
                    print("warning: negatively priced bundle avoided")
                continue

            bidder_bids[frozenset(bundle)] = price

            sub_candidates = []
            for item in bundle:
                bundle_mask = np.full(self.n_items, 0)
                bundle_mask[item] = 1

                while bundle_mask.sum() < len(bundle):
                    item = choose_next_item(bundle_mask, private_interests, compats)
                    bundle_mask[item] = 1

                sub_bundle = np.nonzero(bundle_mask)[0]
                sub_price = private_values[sub_bundle].sum() + np.power(len(sub_bundle), 1 + self.additivity)
                if self.integers:
                    sub_price = int(sub_price)
                sub_candidates.append((sub_bundle, sub_price))

            budget = self.budget_factor * price
            min_resale_value = self.resale_factor * values[bundle].sum()
            ranked_candidates = [
                sub_candidates[i]
                for i in np.argsort([-price for bundle, price in sub_candidates])
            ]
            for bundle, price in ranked_candidates:
                if len(bidder_bids) >= self.max_n_sub_bids + 1 or len(bids) + len(bidder_bids) >= self.n_bids:
                    break

                if price < 0:
                    if self.warnings:
                        print("warning: negatively priced substitutable bundle avoided")
                    continue

                if price > budget:
                    if self.warnings:
                        print("warning: over priced substitutable bundle avoided")
                    continue

                if values[bundle].sum() < min_resale_value:
                    if self.warnings:
                        print("warning: substitutable bundle below min resale value avoided")
                    continue

                if frozenset(bundle) in bidder_bids:
                    if self.warnings:
                        print("warning: duplicated substitutable bundle avoided")
                    continue

                bidder_bids[frozenset(bundle)] = price

            if len(bidder_bids) > 2:
                dummy_item = [self.n_items + n_dummy_items]
                n_dummy_items += 1
            else:
                dummy_item = []

            for bundle, price in bidder_bids.items():
                bids.append((list(bundle) + dummy_item, price))

        with open(file_path, "w") as file:
            bids_per_item = [[] for _ in range(self.n_items + n_dummy_items)]

            file.write("maximize\nOBJ:")
            for i, bid in enumerate(bids):
                bundle, price = bid
                file.write(f" +{price} x{i+1}")
                for item in bundle:
                    bids_per_item[item].append(i)

            file.write("\n\nsubject to\n")
            for item_bids in bids_per_item:
                if item_bids:
                    for i in item_bids:
                        file.write(f" +1 x{i+1}")
                    file.write(" <= 1\n")

            file.write("\nbinary\n")
            for i in range(len(bids)):
                file.write(f" x{i+1}")
