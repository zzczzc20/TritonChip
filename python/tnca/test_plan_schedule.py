"""tnca.plan.Plan's code schedule, without a device: which kernels a pass must write into the code store,
what brings the store to the state a pass ends in, and what gives it back."""
import unittest

from tnca.plan import Plan, layout


class _Module:
    def __init__(self, name, addr, size):
        self.name, self.code_addr, self.code_size, self.alive = name, addr, size, True


class _Lock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Session:
    def __init__(self, modules):
        self._modules, self._lock = modules, _Lock()


def plan_of(resident, launches):
    """A Plan whose launches are `launches` (modules, in order) on a session holding `resident`."""
    plan = Plan.__new__(Plan)
    plan.session, plan.name = _Session(resident), 'test'
    plan._code, plan._keys, plan._launches = {}, {}, []
    for module in list(resident) + list(launches):
        key = (module.code_addr, module.code_size, module.name)
        plan._keys[id(module)] = key
        plan._code[key] = module.name.encode().ljust(16, b'\0')
    for module in launches:
        plan._launches.append(dict(kind='launch', name=module.name, code=plan._keys[id(module)]))
    return plan


class Schedule(unittest.TestCase):
    def test_everything_resident_writes_nothing(self):
        a, b = _Module('a', 0, 64), _Module('b', 64, 64)
        prime, entries, restore = plan_of([a, b], [a, b, a]).schedule()
        self.assertEqual((prime, restore), ([], []))
        self.assertEqual([e['name'] for e in entries], ['a', 'b', 'a'])
        self.assertTrue(all(e['kind'] == 'launch' for e in entries))

    def test_two_kernels_at_one_address_alternate(self):
        # b was evicted for c, which sits where b was: a pass needs both there in turn
        a, c = _Module('a', 0, 64), _Module('c', 64, 64)
        b = _Module('b', 64, 64)
        prime, entries, restore = plan_of([a, c], [a, b, c, a]).schedule()
        kinds = [(e['kind'], e['name']) for e in entries]
        self.assertEqual(kinds, [('launch', 'a'), ('code', 'b'), ('launch', 'b'), ('code', 'c'), ('launch', 'c'),
                                 ('launch', 'a')])
        self.assertEqual(prime, [])            # a pass ends with c there, as the session has it
        self.assertEqual(restore, [])

    def test_a_pass_that_ends_elsewhere_is_primed_and_restored(self):
        # the pass ends with b where the session keeps c
        a, c = _Module('a', 0, 64), _Module('c', 64, 64)
        b = _Module('b', 64, 64)
        prime, entries, restore = plan_of([a, c], [c, b]).schedule()
        self.assertEqual([(e['kind'], e['name']) for e in prime], [('code', 'b')])
        self.assertEqual([(e['kind'], e['name']) for e in entries],
                         [('code', 'c'), ('launch', 'c'), ('code', 'b'), ('launch', 'b')])
        self.assertEqual([(e['kind'], e['name']) for e in restore], [('code', 'c')])

    def test_an_overlapping_kernel_displaces_its_neighbours(self):
        a, b = _Module('a', 0, 64), _Module('b', 64, 64)
        wide = _Module('wide', 32, 64)          # over the end of a and the start of b
        prime, entries, restore = plan_of([a, b], [wide, a]).schedule()
        self.assertEqual([(e['kind'], e['name']) for e in entries],
                         [('code', 'wide'), ('launch', 'wide'), ('code', 'a'), ('launch', 'a')])
        self.assertEqual(sorted(e['name'] for e in restore), ['b'])


class Layout(unittest.TestCase):
    """The plan's own placement of its kernels in the code store."""

    @staticmethod
    def keys(*kernels):
        return [(0x9000, size, name) for name, size in kernels]       # where the session has them does not matter

    def test_kernels_that_fit_lie_end_to_end(self):
        a, b, c = self.keys(('a', 100), ('b', 64), ('c', 200))
        self.assertEqual(layout([a, b, a, c], 0, 1024), {a: 0, b: 128, c: 192})

    def test_the_repeated_kernels_stay_and_the_rest_share_the_end(self):
        # a layer's two kernels eight times, then three kernels once each: 64 * 2 + 3 * 128 does not fit 384
        x, y, h, g, f = self.keys(('x', 64), ('y', 64), ('h', 128), ('g', 128), ('f', 128))
        placed = layout([x, y] * 8 + [h, g, f], 0, 384)
        self.assertEqual((placed[x], placed[y]), (0, 64))
        self.assertEqual(placed[h], 128)                       # the first of the single-use ones stays too
        self.assertEqual((placed[g], placed[f]), (256, 256))   # the other two take the swap area in turn

    def test_a_pass_of_the_layout_writes_only_the_swapped_kernels(self):
        x, y, h, g, f = (_Module(name, 0x9000 + 256 * i, size)
                         for i, (name, size) in enumerate((('x', 64), ('y', 64), ('h', 128), ('g', 128), ('f', 128))))
        launches = [x, y] * 8 + [h, g, f]
        plan = plan_of([], launches)
        placed = layout([entry['code'] for entry in plan._launches], 0, 384)
        for entry in plan._launches:
            key = (placed[entry['code']], entry['code'][1], entry['code'][2])
            plan._code[key] = plan._code[entry['code']]
            entry['code'] = key
        prime, entries, restore = plan.schedule()
        self.assertEqual([e['name'] for e in entries if e['kind'] == 'code'], ['g', 'f'])
        self.assertEqual(sorted(e['name'] for e in prime), ['f', 'h', 'x', 'y'])
        self.assertEqual(restore, [])

    def test_a_kernel_larger_than_the_store_is_refused(self):
        from tnca.errors import AdmissionError
        with self.assertRaises(AdmissionError):
            layout(self.keys(('a', 2048)), 0, 1024)


if __name__ == '__main__':
    unittest.main()
