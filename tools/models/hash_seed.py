"""Start a model script again under a fixed string-hash seed. Standard library only: it runs before any
heavy import, so the second start costs an interpreter start and nothing else."""


def pin():
    """Start the interpreter again with string hashing fixed, before anything heavy is imported.

    The persistent FX graph cache is keyed on the traced graph, and under hash randomisation the whole-model
    graphs come out differently in every process: on the U280 host a second process hit 1 of 4 graphs and spent
    326 s compiling; with the seed fixed it hit 4 of 4 and spent 117 s (2026-11-24). The seed cannot be set from
    inside a running interpreter, so a script start that has no fixed seed is replaced by one that has.
    TNCA_PIN_HASH_SEED=0 switches this off. An isolated start (-I / -E) ignored every PYTHON* variable; its
    replacement keeps that by dropping them all and then setting the one it needs.
    """
    import os
    import re
    import sys
    if os.environ.get('TNCA_PIN_HASH_SEED', '1') != '1' or os.environ.get('TNCA_HASH_SEED_PINNED') == '1':
        return
    ignored = bool(sys.flags.ignore_environment)
    if not sys.flags.hash_randomization or (not ignored and os.environ.get('PYTHONHASHSEED', '').isdigit()):
        return
    original = list(getattr(sys, 'orig_argv', ()))[1:]
    options = []
    while original and original[0].startswith('-') and original[0] != '-':
        options.append(original.pop(0))
    if not original or any(not re.fullmatch(r'-[IEsSuBOqdvb]+', option) for option in options):
        return  # an interpreter command line this does not know how to repeat
    env = dict(os.environ)
    if ignored:
        env = {key: value for key, value in env.items() if not key.startswith('PYTHON')}
        options = [option for option in ('-' + option[1:].replace('I', 's').replace('E', '') for option in options)
                   if option != '-']
    env.update(PYTHONHASHSEED='0', TNCA_HASH_SEED_PINNED='1')
    os.execve(sys.executable, [sys.executable, *options, *original], env)
