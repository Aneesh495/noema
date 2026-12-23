"""Index metadata must agree with the path, not just the computed root."""
from dataclasses import replace
import hashlib
import unittest

from noema.artifacts.merkle import MerkleAuditTree


class MerkleIndexTests(unittest.TestCase):
    def test_valid_paths_including_odd_leaves(self):
        for count in range(1, 8):
            tree = MerkleAuditTree([hashlib.sha256(str(i).encode()).hexdigest()
                                    for i in range(count)])
            for index in range(count):
                self.assertTrue(tree.generate_proof(index).verify())

    def test_index_and_path_must_agree(self):
        tree = MerkleAuditTree([hashlib.sha256(str(i).encode()).hexdigest()
                                for i in range(4)])
        proof = tree.generate_proof(2)
        for invalid in (-1, True, 2.0, 0, 3, 6):
            with self.subTest(index=invalid):
                self.assertFalse(replace(proof, leaf_index=invalid).verify())
        bad_path = tuple(("unknown" if direction == "right" else direction, sibling)
                         for direction, sibling in proof.audit_path)
        self.assertFalse(replace(proof, audit_path=bad_path).verify())
        one = MerkleAuditTree([proof.leaf_hash]).generate_proof(0)
        self.assertFalse(replace(one, leaf_index=1).verify())


if __name__ == "__main__":
    unittest.main()
