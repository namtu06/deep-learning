"""Helpers for Exercise 6: the code behind the tests, and what the notebook needs for grading.

You do not need to read or change this file to do the exercise. Keep it in the same folder as ex6.ipynb.
At grading, the original version of this file is used.
"""
import copy
import io
import math
import os
import re
import sys
import time
import types
import warnings
from contextlib import contextmanager
from unittest import mock

import torch
import torch.nn as nn

NOISE_SIZE = 100
MODEL_FILES = ('best_generator.pth', 'best_discriminator.pth')
# Task 4: the highest FID of each level of the saved generator (levels 1, 2 and 3), measured by generator_fid()
LEVELS = (100, 60, 40)
N_IMAGES, N_REFERENCE = 1000, 2000      # each measurement: 1000 generated images against 2000 real test images

# The scored tests, in the order of the notebook, with their points
SCORED_TESTS = [
    ('Task 1.1: Discriminator (visible test)', 2),
    ('Task 1.1: Discriminator (hidden test)', 1),
    ('Task 1.2: Generator (visible test)', 2),
    ('Task 1.2: Generator (hidden test)', 1),
    ('Task 2: loss_and_optimizer() (visible test)', 2),
    ('Task 3.1: forward_discriminator() (visible test)', 2),
    ('Task 3.1: forward_discriminator() (hidden test)', 1),
    ('Task 3.2: forward_generator() (visible test)', 2),
    ('Task 3.2: forward_generator() (hidden test)', 1),
    ('Task 3.3: train_gan() (visible test)', 2),
    ('Task 3.3: train_gan() (hidden test)', 1),
] + [(f'Task 4: your saved generator, level {i} (FID at most {limit})', 1) for i, limit in enumerate(LEVELS, 1)]

_results = {}               # test name -> None if it passed, else the reason
_submitted = {}             # file name -> its bytes, read at the start of grading


# ---------------------------------------------------------------------------------------------------------------------
# Grading

@contextmanager
def quiet():
    """No warnings: nbgrader counts a warning (output on stderr) as a failed test."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield


def start_grading(autograding=False):
    """True while the autograder grades the notebook. Then it also keeps a copy of the two model files, read before any
    of your code runs, so that grading looks at exactly the files you submitted."""
    grading = os.environ.get('NBGRADER_EXECUTION') == 'autograde' or bool(autograding)
    if grading:
        for name in MODEL_FILES:
            if os.path.isfile(name):
                with open(name, 'rb') as f:
                    _submitted[name] = f.read()
    return grading


def training_allowed(skip_training):
    """Training runs only when you run the notebook yourself: never while nbgrader grades or validates it."""
    return not skip_training and not os.environ.get('NBGRADER_EXECUTION')


def data_folder(dataset_path, ta_data_path=None, grading=False):
    """The folder for MNIST: during grading, the TA's copy (EX6_DATASET_PATH, or TA_data_path in the hidden cell);
    otherwise dataset_path. torchvision downloads MNIST into it if it is not there yet."""
    folder = os.environ.get('EX6_DATASET_PATH') or ta_data_path
    if grading and not folder:
        raise RuntimeError('TA: no data folder for grading. Set the environment variable EX6_DATASET_PATH to a folder '
                       'for MNIST outside the course folder (torchvision downloads MNIST into it once), or '
                       'TA_data_path in the hidden cell at the top of the notebook. The tests of Task 4 need it.')
    return folder or dataset_path


def run_test(name, check):
    """Run one test. check() raises an error if something is wrong; the result also goes into the feedback file."""
    try:
        try:
            with quiet():
                check()
        except NameError as error:
            tb = error.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            frame = tb.tb_frame
            while frame.f_back and frame.f_code.co_name in ('<listcomp>', '<genexpr>', '<dictcomp>', '<setcomp>'):
                frame = frame.f_back
            if not (frame.f_code.co_name == '<lambda>' or frame.f_code.co_name.startswith('test_')):
                raise                   # a name missing inside the student's own code: keep the error as it is
            # a name the test itself needs was never defined: say why, not just the name
            missing = re.search(r"name '(\w+)' is not defined", str(error))
            missing = missing.group(1) if missing else str(error)
            raise AssertionError(f'{missing} is not defined, so this test could not run: the cell that should define it '
                                 f'raised an error (see that cell) or was not run.') from None
    except NotImplementedError:
        message = ('NotImplementedError: a function this test calls still raises NotImplementedError(): remove the line '
                   'raise NotImplementedError() from the cell where you wrote your code.')
        _results[name] = message
        raise NotImplementedError(message) from None
    except BaseException as error:
        _results[name] = str(error) if isinstance(error, AssertionError) else f'{type(error).__name__}: {error}'
        raise
    _results[name] = None
    print(f'\033[92m{name}: passed\033[0m')


def write_feedback(path, ta_name):
    """The feedback file: every scored test that failed or did not run, and the 0-point checks that failed."""
    lines = []
    for name, points in SCORED_TESTS:
        if name not in _results:
            lines.append(f'{name}, {points} point(s): did not run (its cell was deleted, or did not get that far).')
        elif _results[name] is not None:
            lines.append(f'{name}, {points} point(s): {_results[name]}')
    scored = {name for name, _ in SCORED_TESTS}
    for name, reason in _results.items():
        if name not in scored and reason is not None:
            lines.append(f'{name}: {reason}')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n' if lines else 'No problems found. Good job!\n')
        f.write(f'Contact your TA if you need more feedback. Responsible TA: {ta_name}\n')


def _error(e):
    """An error of the student's code, in one line."""
    return f'{type(e).__name__}: {str(e).strip().splitlines()[0] if str(e).strip() else ""}'[:300]


def _seeded(seed=0):
    """Run with a fixed random seed, and leave the notebook's random state as it was."""
    state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    return state


# ---------------------------------------------------------------------------------------------------------------------
# Visible tests of Task 1

def last_output(model, cls, x):
    """model(x), and the output of the last module of class cls that ran (None if none ran)."""
    outputs = []
    hooks = [m.register_forward_hook(lambda m, i, o: outputs.append(o)) for m in model.modules() if isinstance(m, cls)]
    try:
        out = model(x)
    finally:
        for hook in hooks:
            hook.remove()
    return out, (outputs[-1] if outputs else None)


def _count(model, cls):
    return sum(isinstance(m, cls) for m in model.modules())


def _parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def check_discriminator(Discriminator):
    state = _seeded(0)
    try:
        model = Discriminator()
        out = model(torch.randn(4, 1, 32, 32))
    finally:
        torch.random.set_rng_state(state)
    errors = []
    if tuple(out.shape) != (4, 1):
        errors.append(f'For 4 images of shape (1, 32, 32), the output should have shape (4, 1), but it has shape '
                      f'{tuple(out.shape)}. Squeeze only the last two dimensions of the last layer\'s output (4, 1, 1, 1).')
    n_conv, n_bn = _count(model, nn.Conv2d), _count(model, nn.BatchNorm2d)
    if n_conv != 4:
        errors.append(f'The discriminator should have 4 Conv2d layers, but it has {n_conv}.')
    if n_bn != 3:
        errors.append(f'The discriminator should have 3 BatchNorm2d layers (none after the last Conv2d), but it has {n_bn}.')
    assert not errors, ' '.join(errors)


def check_generator(Generator):
    state = _seeded(0)
    try:
        model = Generator(NOISE_SIZE)
        out = model(torch.randn(4, NOISE_SIZE, 1, 1))
    finally:
        torch.random.set_rng_state(state)
    errors = []
    if tuple(out.shape) != (4, 1, 32, 32):
        errors.append(f'For noise of shape (4, {NOISE_SIZE}, 1, 1), the output should have shape (4, 1, 32, 32), but it '
                      f'has shape {tuple(out.shape)}. Check the kernel size, stride and padding of each layer.')
    n_conv, n_bn = _count(model, nn.ConvTranspose2d), _count(model, nn.BatchNorm2d)
    if n_conv != 4:
        errors.append(f'The generator should have 4 ConvTranspose2d layers, but it has {n_conv}.')
    if n_bn != 3:
        errors.append(f'The generator should have 3 BatchNorm2d layers (none after the last ConvTranspose2d), but it '
                      f'has {n_bn}.')
    assert not errors, ' '.join(errors)


# ---------------------------------------------------------------------------------------------------------------------
# Small stand-in models for the tests of Tasks 2 and 3. They are not the models of Task 1, so a mistake in Task 1 does
# not cost points in Tasks 2 and 3.

class ToyGenerator(nn.Module):
    """noise (batch, 100, 1, 1) -> images (batch, 1, 32, 32) in (-1, 1). With depends_on_noise=False every noise gives
    the same images, so that a test can follow the training exactly whatever noise train_gan() draws."""

    def __init__(self, depends_on_noise=True, seed=10):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.depends_on_noise = depends_on_noise
        self.image = nn.Parameter(torch.randn(1, 1, 32, 32, generator=g) * 0.5)
        self.mix = nn.Parameter(torch.randn(NOISE_SIZE, 32 * 32, generator=g) * 0.05)

    def forward(self, noise):
        if not (isinstance(noise, torch.Tensor) and noise.dim() == 4 and tuple(noise.shape[1:]) == (NOISE_SIZE, 1, 1)):
            shape = tuple(noise.shape) if isinstance(noise, torch.Tensor) else type(noise).__name__
            raise AssertionError(f'The noise given to the generator should have shape (number of images, {NOISE_SIZE}, '
                                 f'1, 1), but it has shape {shape}.')
        x = self.image.expand(noise.size(0), 1, 32, 32)
        if self.depends_on_noise:
            x = x + (noise.flatten(1) @ self.mix).view(-1, 1, 32, 32)
        return torch.tanh(x)


class ToyDiscriminator(nn.Module):
    """images (batch, 1, 32, 32) -> probabilities (batch, 1)."""

    def __init__(self, seed=11):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(torch.randn(32 * 32, 1, generator=g) * 0.05)
        self.bias = nn.Parameter(torch.full((1,), 0.2))

    def forward(self, images):
        if not (isinstance(images, torch.Tensor) and images.dim() == 4 and tuple(images.shape[1:]) == (1, 32, 32)):
            shape = tuple(images.shape) if isinstance(images, torch.Tensor) else type(images).__name__
            raise AssertionError(f'The discriminator was given images of shape {shape}; expected (number of images, 1, '
                                 f'32, 32).')
        return torch.sigmoid(images.flatten(1) @ self.weight + self.bias)


def toy_models(device, depends_on_noise=True):
    return ToyGenerator(depends_on_noise).to(device), ToyDiscriminator().to(device)


def toy_batch(device, n=4, seed=12):
    """n "real" images, in [-1, 1], that the toy discriminator takes for real ones more often than the fake ones,
    and n noise vectors."""
    g = torch.Generator().manual_seed(seed)
    real = (torch.rand(n, 1, 32, 32, generator=g) * 2 - 1).clamp(-1, 1)
    w = ToyDiscriminator().weight.detach().view(1, 1, 32, 32)
    real = (0.6 * real + 0.4 * torch.sign(w)).clamp(-1, 1)
    noise = torch.randn(n, NOISE_SIZE, 1, 1, generator=g)
    return real.to(device), noise.to(device)


def _bce(p, label):
    return nn.functional.binary_cross_entropy(p, torch.full_like(p, float(label)))


# ---------------------------------------------------------------------------------------------------------------------
# Visible test of Task 2

def check_loss_and_optimizer(loss_and_optimizer, device):
    G, D = toy_models(device)
    result = loss_and_optimizer(G, D)
    assert isinstance(result, (tuple, list)) and len(result) == 3, (
        'loss_and_optimizer() should return three values: the criterion, the generator\'s optimizer and the '
        'discriminator\'s optimizer.')
    criterion, g_opt, d_opt = result
    errors = []
    if not isinstance(criterion, nn.BCELoss):
        errors.append(f'The criterion should be nn.BCELoss() (the discriminator ends with a sigmoid), but it is '
                      f'{type(criterion).__name__}.')
    ids = lambda params: {id(p) for p in params}  # noqa: E731
    for name, opt, model, other, what in (('g_optimizer', g_opt, G, D, 'generator'),
                                          ('d_optimizer', d_opt, D, G, 'discriminator')):
        if not isinstance(opt, torch.optim.Adam):
            errors.append(f'{name} should be torch.optim.Adam, but it is {type(opt).__name__}.')
            if not isinstance(opt, torch.optim.Optimizer):
                continue
        held = ids(p for group in opt.param_groups for p in group['params'])
        if held != ids(model.parameters()):
            if held == ids(other.parameters()):
                errors.append(f'{name} holds the parameters of the other model: it should optimize the {what}\'s '
                              f'parameters.')
            else:
                errors.append(f'{name} should hold exactly the parameters of the {what} ({what}.parameters()).')
    assert not errors, ' '.join(errors)


# ---------------------------------------------------------------------------------------------------------------------
# Visible tests of Task 3.1 and 3.2

def _close(a, b):
    return abs(a - b) <= 1e-4 * max(1.0, abs(b))


def _scalar_loss(loss, fname):
    assert isinstance(loss, torch.Tensor) and loss.numel() == 1, (
        f'The loss that {fname}() returns should be a tensor with one value, but it is '
        f'{type(loss).__name__ if not isinstance(loss, torch.Tensor) else f"a tensor of shape {tuple(loss.shape)}"}.')
    return float(loss.detach())


def call_forward_discriminator(forward_discriminator, device):
    """forward_discriminator() on the toy models; returns (models, inputs, result)."""
    G, D = toy_models(device)
    real, noise = toy_batch(device)
    result = forward_discriminator(G, D, nn.BCELoss(), real, noise, device)
    assert isinstance(result, (tuple, list)) and len(result) == 3, (
        'forward_discriminator() should return three values: the loss, the real labels and the fake labels.')
    return (G, D), (real, noise), result


def check_forward_discriminator(forward_discriminator, device):
    (G, D), (real, noise), (loss, _, _) = call_forward_discriminator(forward_discriminator, device)
    got = _scalar_loss(loss, 'forward_discriminator')
    with torch.no_grad():
        p_fake, p_real = D(G(noise)), D(real)
        want = float(_bce(p_fake, 0) + _bce(p_real, 1))
        options = {'swapped': float(_bce(p_fake, 1) + _bce(p_real, 0)), 'mean': want / 2,
                   'real only': float(_bce(p_real, 1)), 'fake only': float(_bce(p_fake, 0))}
    if _close(got, want):
        return
    hints = {'swapped': 'The labels are swapped: the real images should get label 1 and the fake images label 0.',
             'mean': 'The loss is the mean of the two losses; return their sum.',
             'real only': 'The loss has only the part of the real images; add the loss of the fake images.',
             'fake only': 'The loss has only the part of the fake images; add the loss of the real images.'}
    hint = next((hints[k] for k, v in options.items() if _close(got, v)), '')
    raise AssertionError((hint + ' ' if hint else '') +
                         f'With small test models, the loss is {got:.4f}, but it should be {want:.4f}: the criterion '
                         f'of the fake images (generator(noise), the noise given to the function) with label 0, plus '
                         f'that of the real images with label 1.')


def call_forward_generator(forward_generator, device):
    G, D = toy_models(device)
    _, noise = toy_batch(device)
    result = forward_generator(G, D, nn.BCELoss(), noise, device)
    assert isinstance(result, (tuple, list)) and len(result) == 2, (
        'forward_generator() should return two values: the loss and the labels.')
    return (G, D), noise, result


def check_forward_generator(forward_generator, device):
    (G, D), noise, (loss, _) = call_forward_generator(forward_generator, device)
    got = _scalar_loss(loss, 'forward_generator')
    with torch.no_grad():
        p_fake = D(G(noise))
        want, zeros = float(_bce(p_fake, 1)), float(_bce(p_fake, 0))
    if _close(got, want):
        return
    hint = ('The labels should be 1: the generator wants the discriminator to take its images for real ones. '
            if _close(got, zeros) else '')
    raise AssertionError(hint + f'With small test models, the loss is {got:.4f}, but it should be {want:.4f}: the '
                                f'criterion of the discriminator\'s output on generator(noise), the noise given to '
                                f'the function, with label 1.')


# ---------------------------------------------------------------------------------------------------------------------
# Task 3.3: train_gan() on the toy models, for one epoch of three batches

class _Recorder:
    def __init__(self):
        self.calls = []

    def count(self, what):
        return sum(c == what for c in self.calls)


def _losses():
    """Stand-ins for forward_discriminator() and forward_generator(), used when yours raise an error on the test
    models, so that train_gan() can still be tested."""
    def fd(generator, discriminator, criterion, real_images, noise, device):
        fake = generator(noise).detach()
        loss = ((discriminator(real_images) - 1) ** 2).mean() + (discriminator(fake) ** 2).mean()
        n = real_images.size(0)
        return loss, torch.ones(n, 1, device=real_images.device), torch.zeros(n, 1, device=real_images.device)

    def fg(generator, discriminator, criterion, noise, device):
        loss = ((discriminator(generator(noise)) - 1) ** 2).mean()
        return loss, torch.ones(noise.size(0), 1, device=noise.device)
    return fd, fg


def train_gan_setup(train_gan, batch_size, device, g_lr=1.0, d_lr=0.01):
    """What the tests of Task 3.3 need: the toy models, their SGD optimizers, a loader of three batches of batch_size
    images, and the loss functions train_gan() will call (yours, or the stand-ins if yours raise on the toy models).
    The two learning rates keep the toy models balanced, so that neither wins at once and every step leaves a trace:
    with the same rate for both, the toy discriminator is sure of itself after one step and the generator's gradients
    vanish."""
    from torch.utils.data import DataLoader, TensorDataset
    batch_size = int(batch_size) if isinstance(batch_size, int) and batch_size > 1 else 32
    g = torch.Generator().manual_seed(13)
    real = (torch.rand(3 * batch_size, 1, 32, 32, generator=g) * 2 - 1)
    loader = DataLoader(TensorDataset(real, torch.zeros(3 * batch_size)), batch_size=batch_size, shuffle=False)
    namespace = train_gan.__globals__
    fd, fg = namespace.get('forward_discriminator'), namespace.get('forward_generator')
    sub_fd, sub_fg = _losses()
    G, D = toy_models(device, depends_on_noise=False)
    real_b, noise_b = real[:batch_size].to(device), torch.randn(batch_size, NOISE_SIZE, 1, 1).to(device)
    used = {}
    try:
        with quiet():
            r = fd(copy.deepcopy(G), copy.deepcopy(D), nn.BCELoss(), real_b, noise_b, device)
            r[0].backward()
        used['fd'] = fd
    except Exception:
        used['fd'] = sub_fd
    try:
        with quiet():
            r = fg(copy.deepcopy(G), copy.deepcopy(D), nn.BCELoss(), noise_b, device)
            r[0].backward()
        used['fg'] = fg
    except Exception:
        used['fg'] = sub_fg
    return dict(loader=loader, G=G, D=D, g_opt=torch.optim.SGD(G.parameters(), lr=g_lr),
                d_opt=torch.optim.SGD(D.parameters(), lr=d_lr), fd=used['fd'], fg=used['fg'], namespace=namespace,
                substituted=[n for n, f, orig in (('forward_discriminator', used['fd'], fd),
                                                   ('forward_generator', used['fg'], fg)) if f is not orig],
                batches=len(loader), g_lr=g_lr, d_lr=d_lr)


def run_train_gan(train_gan, setup, noise_size, device):
    """Call train_gan() for one epoch on the toy models; count the steps, the zero_grad() calls and the calls of the
    two loss functions. Returns the recorder."""
    rec = _Recorder()
    ns = setup['namespace']
    saved = {k: ns.get(k) for k in ('forward_discriminator', 'forward_generator')}

    def wrap(f, what):
        def inner(*args, **kwargs):
            rec.calls.append(what)
            return f(*args, **kwargs)
        return inner
    ns['forward_discriminator'], ns['forward_generator'] = wrap(setup['fd'], 'fd'), wrap(setup['fg'], 'fg')
    G, D, g_opt, d_opt = setup['G'], setup['D'], setup['g_opt'], setup['d_opt']
    patches = [mock.patch.object(g_opt, 'step', wraps=g_opt.step, side_effect=lambda *a, **k: rec.calls.append('g_step') or g_opt.__class__.step(g_opt)),
               mock.patch.object(d_opt, 'step', side_effect=lambda *a, **k: rec.calls.append('d_step') or d_opt.__class__.step(d_opt))]
    for owner, what in ((g_opt, 'g_zero'), (G, 'g_zero'), (d_opt, 'd_zero'), (D, 'd_zero')):
        method = owner.__class__.zero_grad
        patches.append(mock.patch.object(owner, 'zero_grad', side_effect=(
            lambda *a, _o=owner, _m=method, _w=what, **k: rec.calls.append(_w) or _m(_o, *a, **k))))
    try:
        for p in patches:
            p.start()
        try:
            train_gan(G, D, g_opt, d_opt, setup['loader'], noise_size, nn.BCELoss(), device, max_epochs=1, verbose=False)
        except AssertionError as e:
            raise AssertionError(f'train_gan() failed: {e}') from None
        except Exception as e:
            raise AssertionError(f'train_gan() raised {_error(e)}') from None
    finally:
        for p in patches:
            p.stop()
        ns.update(saved)
    return rec


def check_train_gan(train_gan, batch_size, noise_size, device):
    setup = train_gan_setup(train_gan, batch_size, device)
    G0, D0 = copy.deepcopy(setup['G']), copy.deepcopy(setup['D'])
    rec = run_train_gan(train_gan, setup, noise_size, device)
    n = setup['batches']
    errors = []
    for what, name in (('d_step', 'd_optimizer.step()'), ('g_step', 'g_optimizer.step()')):
        if rec.count(what) != n:
            errors.append(f'{name} should be called once for each batch: it was called {rec.count(what)} times for '
                          f'{n} batches.')
    if not errors:
        G1, D1 = expected_training(setup, noise_size, device)     # with your own loss functions
        for model, start, want, what in ((setup['D'], D0, D1, 'discriminator'), (setup['G'], G0, G1, 'generator')):
            unchanged = lambda m: all(torch.equal(a, b) for a, b in zip(m.parameters(), start.parameters()))  # noqa: E731
            if unchanged(model) and not unchanged(want):
                errors.append(f'The {what}\'s parameters did not change during training: call backward() on its loss '
                              f'and then its optimizer\'s step(), and reset the gradients before backward(), not '
                              f'between backward() and step().')
    assert not errors, ' '.join(errors)


def expected_training(setup, noise_size, device, zero_d=True, zero_g=True):
    """The parameters of the toy models after the expected loop: for each batch, d_optimizer.zero_grad(),
    forward_discriminator(), backward(), d_optimizer.step(); then the same for the generator."""
    G, D = toy_models(device, depends_on_noise=False)
    g_opt, d_opt = torch.optim.SGD(G.parameters(), lr=setup['g_lr']), torch.optim.SGD(D.parameters(), lr=setup['d_lr'])
    crit = nn.BCELoss()
    for real, _ in setup['loader']:
        real = real.to(device)
        noise = torch.randn(real.size(0), noise_size, 1, 1).to(device)
        if zero_d:
            d_opt.zero_grad()
        setup['fd'](G, D, crit, real, noise, device)[0].backward()
        d_opt.step()
        if zero_g:
            g_opt.zero_grad()
        setup['fg'](G, D, crit, noise, device)[0].backward()
        g_opt.step()
    return G, D


def same_parameters(a, b, atol=1e-5):
    return all(torch.allclose(x, y, atol=atol, rtol=1e-4) for x, y in zip(a.parameters(), b.parameters()))


# ---------------------------------------------------------------------------------------------------------------------
# The trained models

def submitted_file(name, grading):
    """The bytes of a model file: during grading the copy taken at the start, otherwise the file next to the notebook."""
    if grading:
        return _submitted.get(name)
    if os.path.isfile(name):
        with open(name, 'rb') as f:
            return f.read()
    return None


def load_trained_models(generator, discriminator, grading):
    """Load best_generator.pth and best_discriminator.pth into the two models. Returns the problems (an empty list if
    both loaded); never raises, so that the rest of the notebook runs."""
    problems = []
    for model, name in ((generator, MODEL_FILES[0]), (discriminator, MODEL_FILES[1])):
        data = submitted_file(name, grading)
        if data is None:
            problems.append(f'{name} was not found next to the notebook' + ('.' if grading else
                            ': train the models first (skip_training = False).'))
            continue
        try:
            with quiet():
                state = torch.load(io.BytesIO(data), map_location='cpu', weights_only=False)
            model.load_state_dict(state.state_dict() if isinstance(state, nn.Module) else state)
        except Exception as e:
            problems.append(f'{name} could not be loaded into your {type(model).__name__}: {_error(e)[:200]}')
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# Measuring the generator during training (not graded)

CLASSIFIER_FILE = 'mnist_classifier.pth'


class MnistClassifier(nn.Module):
    """A small CNN trained on MNIST (mnist_classifier.pth, which comes with this notebook). It is used only to measure
    the generator: its 64 features before the last layer, and its prediction of the digit."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 4 * 4, 64), nn.ReLU())
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        return self.head(self.features(x))


def load_classifier(device, path=CLASSIFIER_FILE):
    """The classifier of mnist_classifier.pth, or None (with a message) if the file is not there."""
    if not os.path.isfile(path):
        print(f'{path} was not found next to the notebook, so the generator is not measured (the losses are still '
              f'recorded). It comes with the notebook in the zip of the exercise.')
        return None
    model = MnistClassifier()
    with quiet():
        model.load_state_dict(torch.load(path, map_location='cpu'))
    return model.to(device).eval()


def _features(classifier, images, device, batch=500):
    feats, probs = [], []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            x = images[i:i + batch].to(device)
            f = classifier.features(x)
            feats.append(f.cpu().double())          # float64 on the CPU (MPS has no float64)
            probs.append(torch.softmax(classifier.head(f), 1).cpu().double())
    return torch.cat(feats), torch.cat(probs)


def _check_images(images):
    """The measurements need images of shape (n, 1, 32, 32), like MNIST's after the notebook's transform."""
    if images.dim() != 4 or tuple(images.shape[1:]) != (1, 32, 32):
        raise ValueError(f'the generator makes images of shape {tuple(images.shape[1:])}, not (1, 32, 32) (Task 1.2)')


def frechet_distance(f1, f2):
    """The Frechet distance between Gaussians fitted to two sets of features (the formula of the FID)."""
    mu1, mu2 = f1.mean(0), f2.mean(0)
    c1, c2 = torch.cov(f1.T), torch.cov(f2.T)
    w, v = torch.linalg.eigh(c1)
    s1 = (v * w.clamp(min=0).sqrt()) @ v.T
    m = s1 @ c2 @ s1
    tr_sqrt = torch.linalg.eigvalsh((m + m.T) / 2).clamp(min=0).sqrt().sum()
    return float(((mu1 - mu2) ** 2).sum() + c1.trace() + c2.trace() - 2 * tr_sqrt)


def scores_of(feats, probs, real_feats):
    """fid: the Frechet distance of the images' features to those of real images (lower is better); digits: how many
    different digits the images show, from 1 (always the same digit) to 10 (every digit equally often)."""
    mean = probs.mean(0)
    digits = float(torch.exp(-(mean * torch.log(mean.clamp(min=1e-12))).sum()))
    # the FID rounded once, to one decimal, everywhere (the tests of Task 4 compare this value with the limits)
    return dict(fid=round(frechet_distance(feats, real_feats), 1), digits=round(digits, 2))


def generate(generator, noise, device, batch=250):
    """Images of the generator for the given noise, as the notebook shows them: a copy of the generator in training
    mode (its batch norm uses the statistics of the batch), without gradients; the generator itself is not changed."""
    g = copy.deepcopy(generator).train()
    with torch.no_grad():
        return torch.cat([g(noise[i:i + batch].to(device)).cpu() for i in range(0, len(noise), batch)])


GUESS_D = 2 * math.log(2)     # the loss of a discriminator that outputs 0.5 for every image (the sum of two BCEs)
GUESS_G = math.log(2)         # the generator's loss against it


class _NoHandle:
    """Stands in for a display handle outside a notebook, where display() returns None."""
    def update(self, *args, **kwargs):
        pass


def _show(obj, raw=False):
    try:
        from IPython.display import display
        return display(obj, raw=raw, display_id=True) or _NoHandle()
    except Exception:
        return _NoHandle()


def _png(fig):
    from IPython.display import Image
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=72, bbox_inches='tight')
    return Image(data=buf.getvalue())


def _duration(seconds):
    return f'{seconds:.0f} s' if seconds < 90 else f'{seconds / 60:.1f} min'


def _smooth(values, window):
    if len(values) < window or window < 2:
        return list(range(1, len(values) + 1)), values
    t = torch.tensor(values, dtype=torch.float64)
    s = torch.nn.functional.avg_pool1d(t.view(1, 1, -1), window, stride=1).view(-1)
    return list(range(window, len(values) + 1)), s.tolist()


def _tile(images, rows=2):
    """(n, 1, 32, 32) images in [-1, 1] -> one array of rows x n/rows images, with a gap between them."""
    n = len(images) // rows * rows
    x = torch.nn.functional.pad(images[:n, 0], (1, 1, 1, 1), value=-1)
    s = x.shape[-1]
    return x.view(rows, n // rows, s, s).permute(0, 2, 1, 3).reshape(rows * s, n // rows * s)


def draw_losses(fig, h):
    """The losses of both networks at every step: thin lines for single batches, thick lines for their running means,
    and dashed lines for a discriminator that only guesses."""
    fig.clf()
    ax = fig.subplots()
    n = len(h['step'])
    if n:
        window = max(1, min(200, n // 10))
        for key, label, color in (('d_loss', 'discriminator', 'tab:blue'), ('g_loss', 'generator', 'tab:orange')):
            ax.plot(h['step'], h[key], color=color, alpha=0.25, linewidth=0.5)
            x, y = _smooth(h[key], window)
            ax.plot(x, y, color=color, linewidth=2, label=f'{label} (running mean of {window} steps)')
        ax.axhline(GUESS_D, color='tab:blue', linestyle='--', linewidth=1.2, label='a discriminator that only guesses')
        ax.axhline(GUESS_G, color='tab:orange', linestyle='--', linewidth=1.2, label='the generator against it')
        ax.set_yscale('log')
        if h.get('steps_per_epoch'):
            for e in range(h['steps_per_epoch'], n + 1, h['steps_per_epoch']):
                ax.axvline(e, color='gray', linewidth=0.8, linestyle=':')
        ax.legend(fontsize=9, loc='center left', bbox_to_anchor=(1.01, 0.5))
    ax.set_xlabel('training step (batch)' + ('; dotted lines: end of an epoch' if h.get('steps_per_epoch') else ''))
    ax.set_ylabel('loss (log scale)')
    ax.set_title(f'Losses of the two networks, up to step {n}')
    fig.tight_layout()


def draw_measurements(fig, h):
    """The FID of the generator's images and the number of different digits they show, at every measurement."""
    fig.clf()
    ax1, ax2 = fig.subplots(1, 2)
    if h['eval_step']:
        ax1.plot(h['eval_step'], h['fid'], 'o-', color='tab:green', label='your generator')
        if h.get('best'):
            ax1.plot([h['best']['step']], [h['best']['fid']], '*', color='tab:red', markersize=14, zorder=5,
                     label=f"lowest FID, kept ({h['best']['fid']:.1f})")
        if 'real' in h:
            ax1.axhline(h['real']['fid'], color='tab:green', linestyle='--', linewidth=1.2, label='real images')
        for i, limit in enumerate(LEVELS, 1):      # the levels of Task 4
            ax1.axhline(limit, color='0.45', linestyle=':', linewidth=1)
            ax1.text(0.01, limit, f'level {i}: at most {limit}', transform=ax1.get_yaxis_transform(), ha='left',
                     va='bottom', fontsize=8, color='0.3')
        ax1.set_yscale('log')
        ax1.legend(fontsize=9)
        ax2.plot(h['eval_step'], h['digits'], 's-', color='tab:purple', label='your generator')
        if 'real' in h:
            ax2.axhline(h['real']['digits'], color='tab:purple', linestyle='--', linewidth=1.2, label='real images')
        ax2.legend(fontsize=9, loc='lower right')
    else:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, 'No measurements yet' if h.get('measured', True) else
                    'No measurements: mnist_classifier.pth was not found', ha='center', va='center', transform=ax.transAxes)
    ax2.set_ylim(0, 10.5)
    for ax in (ax1, ax2):
        ax.set_xlabel(f"training step (measured every {h.get('eval_every')} steps)")
    ax1.set_ylabel('FID (log scale)')
    ax1.set_title('FID to real images: lower is better')
    ax2.set_ylabel('different digits (of 10)')
    ax2.set_title('How many different digits the generator draws')
    fig.tight_layout()


def draw_images(fig, images, step):
    fig.clf()
    ax = fig.subplots()
    ax.imshow(_tile(images), cmap='gray', vmin=-1, vmax=1)
    ax.axis('off')
    ax.set_title(f'Images of the generator from 16 fixed noise vectors, after step {step}')
    fig.tight_layout()


def _figures():
    import matplotlib.figure
    return (matplotlib.figure.Figure(figsize=(13, 4.2)), matplotlib.figure.Figure(figsize=(13, 3.8)),
            matplotlib.figure.Figure(figsize=(13, 3.6)))


class GanMonitor:
    """Follows the training while it runs: records the losses of every step and redraws their plot every few seconds;
    every eval_every steps (and before the first one) measures the generator and draws the measurements at once; and
    shows images of the generator from 16 fixed noise vectors. It keeps a copy of the generator (and of the
    discriminator, if given) at the measurement with the lowest FID. train_gan() calls step() after each batch; the
    training cell calls finish() at the end, and restore_best() before it saves the models."""

    def __init__(self, real_dataset, device, eval_every=500, generator=None, steps_per_epoch=None,
                 epochs=None, live=True, redraw_seconds=2.0, discriminator=None):
        self.device, self.eval_every, self.steps = device, max(1, int(eval_every)), 0
        self.total = steps_per_epoch * epochs if steps_per_epoch and epochs else None
        self.history = dict(step=[], g_loss=[], d_loss=[], eval_step=[], fid=[], digits=[],
                            steps_per_epoch=steps_per_epoch, eval_every=self.eval_every)
        self.live, self.redraw_seconds, self.start, self.last_draw = live, redraw_seconds, time.time(), 0.0
        self.generator, self.discriminator = generator, discriminator
        self.best = None            # the lowest FID: dict(fid=, step=, generator=state_dict, discriminator=state_dict)
        self.classifier = load_classifier(device)
        self.history['measured'] = self.classifier is not None
        # the images and the noise of Task 4's measurement, the same at every measurement
        real, self.noise = measurement_set(real_dataset)
        if self.classifier is not None:
            feats, probs = _features(self.classifier, real, device)
            self.real_feats = feats[N_IMAGES:]
            self.history['real'] = scores_of(feats[:N_IMAGES], probs[:N_IMAGES], self.real_feats)
        if live:
            self.figs = _figures()
            self.status = _show({'text/plain': 'Training starts ...'}, raw=True)
            self.plots = [_show({'text/plain': text}, raw=True) for text in
                          ('(The plot of the losses appears after the first steps.)',
                           '(The plot of the measurements appears after the first measurement.)',
                           '(The images appear after the first steps.)')]
        if generator is not None:
            self.measure(generator)

    def step(self, generator, g_loss, d_loss):
        self.steps += 1
        self.history['step'].append(self.steps)
        self.history['g_loss'].append(float(g_loss))
        self.history['d_loss'].append(float(d_loss))
        if self.steps % self.eval_every == 0:
            self.measure(generator)
        elif self.live and time.time() - self.last_draw >= self.redraw_seconds:
            self.redraw(generator)

    def measure(self, generator):
        """Measure the generator now, and redraw the plots. A measurement that fails never stops the training."""
        if self.classifier is not None:
            try:
                images = generate(generator, self.noise, self.device)
                _check_images(images)
                s = scores_of(*_features(self.classifier, images, self.device), self.real_feats)
                self.history['eval_step'].append(self.steps)
                for k in ('fid', 'digits'):
                    self.history[k].append(s[k])
                if self.steps and (self.best is None or s['fid'] < self.best['fid']):
                    copy_of = lambda m: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                    self.best = dict(fid=s['fid'], step=self.steps, generator=copy_of(generator),
                                     discriminator=copy_of(self.discriminator) if self.discriminator is not None else None)
                    self.history['best'] = dict(fid=s['fid'], step=self.steps)
            except Exception as e:
                print(f'The generator could not be measured at step {self.steps} ({type(e).__name__}: {e}).')
                self.classifier = None
        self.redraw(generator, measured=True)

    def summary(self):
        """The latest losses and measurement, as text."""
        h, k = self.history, min(100, len(self.history['step']))
        text = []
        if k:
            text.append(f"generator loss {sum(h['g_loss'][-k:]) / k:.2f}, discriminator loss {sum(h['d_loss'][-k:]) / k:.2f} "
                        f"(means of the last {k} steps)")
        if h['eval_step']:
            text.append(f"FID {h['fid'][-1]:.1f}, {h['digits'][-1]:.1f} different digits (step {h['eval_step'][-1]})")
        if h.get('best'):
            text.append(f"lowest FID {h['best']['fid']:.1f} (step {h['best']['step']})")
        return '; '.join(text)

    def redraw(self, generator=None, measured=False, done=False):
        if not self.live:
            return
        self.last_draw = time.time()
        elapsed = time.time() - self.start
        where = f'step {self.steps}' + (f' of {self.total}' if self.total else '')
        if self.history.get('steps_per_epoch') and self.steps:
            where = f"epoch {(self.steps - 1) // self.history['steps_per_epoch'] + 1}, " + where
        left = (f', about {_duration(elapsed / self.steps * (self.total - self.steps))} left'
                if self.total and 0 < self.steps < self.total and not done else '')
        self.status.update({'text/plain': f"{'Training done' if done else 'Training'}: {where}, {_duration(elapsed)}"
                                          f"{left}. {self.summary()}"}, raw=True)
        try:      # a plot must never stop the training
            if self.steps:
                draw_losses(self.figs[0], self.history)
                self.plots[0].update(_png(self.figs[0]))
            if measured and self.history['eval_step']:
                draw_measurements(self.figs[1], self.history)
                self.plots[1].update(_png(self.figs[1]))
            if generator is not None:
                images = generate(generator, self.noise[:16], self.device)
                if images.dim() == 4 and images.shape[1] == 1:
                    draw_images(self.figs[2], images, self.steps)
                    self.plots[2].update(_png(self.figs[2]))
        except Exception as e:
            self.status.update({'text/plain': f'The plots could not be drawn ({type(e).__name__}: {e}).'}, raw=True)

    def finish(self, generator, path='training_history.json'):
        """The last measurement (if the last step was not measured), the final plots, and the record of the training
        saved to path, for the plots at the end of the notebook."""
        if (not self.history['eval_step'] or self.history['eval_step'][-1] != self.steps) and self.classifier is not None:
            self.measure(generator)
        self.redraw(generator, measured=True, done=True)
        self.save(path)

    def restore_best(self, generator, discriminator=None):
        """Put the parameters of the measurement with the lowest FID back into the models (they are then saved as
        best_generator.pth and best_discriminator.pth). Without measurements, the models stay as they are."""
        if self.best is None:
            print('No measurement of the generator during the training: the models of the last step are saved.')
            return
        generator.load_state_dict(self.best['generator'])
        if discriminator is not None and self.best['discriminator'] is not None:
            discriminator.load_state_dict(self.best['discriminator'])
        level = level_of(round(self.best['fid'], 1))
        print(f"The models of step {self.best['step']} are kept: the generator's lowest FID during the training, "
              f"{self.best['fid']:.1f} (level {level} of Task 4).")

    def save(self, path='training_history.json'):
        import json
        with open(path, 'w') as f:
            json.dump(self.history, f)


def load_history(path='training_history.json'):
    import json
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def plot_training(history, generator=None, device=None):
    """The plots of the training, from its record, and images of the generator (if one is given)."""
    from IPython.display import display
    figs = _figures()
    draw_losses(figs[0], history)
    display(_png(figs[0]))
    draw_measurements(figs[1], history)
    display(_png(figs[1]))
    if generator is not None:
        noise = torch.randn(16, NOISE_SIZE, 1, 1, generator=torch.Generator().manual_seed(0))
        draw_images(figs[2], generate(generator, noise, device), history['step'][-1] if history['step'] else 0)
        display(_png(figs[2]))


def measurement_set(real_dataset):
    """The fixed images of every measurement (during training, at the end of the notebook, and in Task 4): 3000 real
    test images (the first 1000 measure real images for comparison, the other 2000 are the reference), and 1000 noise
    vectors for the generator."""
    g = torch.Generator().manual_seed(1)
    idx = torch.randperm(len(real_dataset), generator=g)[:N_IMAGES + N_REFERENCE].tolist()
    real = torch.stack([real_dataset[i][0] for i in idx])
    noise = torch.randn(N_IMAGES, NOISE_SIZE, 1, 1, generator=g)
    return real, noise


def level_of(fid):
    """The level that a generator with this FID reaches (0 to 3)."""
    return sum(fid <= limit for limit in LEVELS)


def measure_generator(generator, real_dataset, device=None):
    """The measurements of a generator (on the CPU, as Task 4 measures it), and for comparison those of real images
    and of an untrained generator."""
    cpu = torch.device('cpu')
    classifier = load_classifier(cpu)
    if classifier is None:
        return None
    real, noise = measurement_set(real_dataset)
    real_feats, real_probs = _features(classifier, real, cpu)
    reference = real_feats[N_IMAGES:]
    images = generate(copy.deepcopy(generator).cpu(), noise, cpu)
    try:
        _check_images(images)
    except ValueError as e:
        print(f'Your generator cannot be measured: {e}.')
        return None
    rows = [('your generator', scores_of(*_features(classifier, images, cpu), reference)),
            ('real images', scores_of(real_feats[:N_IMAGES], real_probs[:N_IMAGES], reference))]
    try:
        with torch.random.fork_rng(devices=[]):     # the notebook's random numbers are not changed
            torch.manual_seed(0)
            untrained = generator.__class__(NOISE_SIZE)
        rows.append(('an untrained generator',
                     scores_of(*_features(classifier, generate(untrained, noise, cpu), cpu), reference)))
    except Exception:
        pass
    print(f"{'':24s} {'FID':>9s} {'different digits':>17s}")
    for name, s in rows:
        print(f"{name:24s} {s['fid']:9.1f} {s['digits']:10.1f} of 10")
    fid = round(rows[0][1]['fid'], 1)
    level = level_of(fid)
    print(f'\nThe FID of this generator reaches level {level} of Task 4 ({level} point{"" if level == 1 else "s"}): '
          + ', '.join(f'level {i}: FID at most {limit}' for i, limit in enumerate(LEVELS, 1)) + '.')
    return rows[0][1]


# ---------------------------------------------------------------------------------------------------------------------
# Task 4: the levels of the saved generator

def mnist_test_images(dataset_path, ta_data_path=None, grading=False):
    """The test images of the notebook (the 20 % of MNIST that the data cell splits off), loaded here from the data
    folder (during grading, the TA's copy of MNIST), not taken from the notebook's variables."""
    from torch.utils.data import random_split
    from torchvision import transforms
    from torchvision.datasets import MNIST
    folder = data_folder(dataset_path, ta_data_path, grading)
    transform = transforms.Compose([transforms.Resize(32), transforms.ToTensor(), transforms.Normalize((0.5), (0.5))])
    try:
        with quiet():
            dataset = MNIST(root=folder, train=True, transform=transform, download=False)
    except RuntimeError:
        raise AssertionError(f'MNIST was not found in {folder}: run the cell that downloads it first.') from None
    return random_split(dataset, [0.8, 0.2], generator=torch.Generator().manual_seed(42))[1]


def submitted_generator(Generator, grading):
    """A new generator of your Generator class with the parameters of best_generator.pth (during grading, the file
    you submitted), on the CPU."""
    name = MODEL_FILES[0]
    data = submitted_file(name, grading)
    if data is None:
        raise AssertionError(f'{name} was not found next to the notebook' + ('.' if grading else
                             ': train the models first (skip_training = False).'))
    try:
        generator = Generator(NOISE_SIZE)
    except Exception as e:
        raise AssertionError(f'Your Generator could not be created ({_error(e)}): see Task 1.2.') from None
    try:
        with quiet():
            state = torch.load(io.BytesIO(data), map_location='cpu', weights_only=False)
        generator.load_state_dict(state.state_dict() if isinstance(state, nn.Module) else state)
    except Exception as e:
        raise AssertionError(f'{name} could not be loaded into your Generator: {_error(e)[:200]}. Did you change '
                             f'your Generator after the training? Then train again.') from None
    return generator.cpu()


def generator_fid(generator, real_dataset):
    """The FID of a generator as Task 4 measures it: on the CPU, 1000 images from fixed noise against 2000 real test
    images, in the features of mnist_classifier.pth; rounded to one decimal."""
    cpu = torch.device('cpu')
    classifier = load_classifier(cpu)
    if classifier is None:
        raise AssertionError(f'{CLASSIFIER_FILE} was not found next to the notebook: it comes with the notebook in the '
                             f'zip of the exercise.')
    real, noise = measurement_set(real_dataset)
    reference, _ = _features(classifier, real[N_IMAGES:], cpu)
    images = generate(generator, noise, cpu)
    try:
        _check_images(images)
    except ValueError as e:
        raise AssertionError(f'Your generator cannot be measured: {e}.') from None
    feats, _ = _features(classifier, images, cpu)
    return round(frechet_distance(feats, reference), 1)


def check_level(level, Generator, dataset_path, ta_data_path=None, grading=False):
    """Task 4: the FID of the saved generator is at most the limit of the level. Measured from the files each time
    (nothing is kept between the tests)."""
    limit = LEVELS[level - 1]
    generator = submitted_generator(Generator, grading)
    fid = generator_fid(generator, mnist_test_images(dataset_path, ta_data_path, grading))
    print(f'The FID of your saved generator (best_generator.pth): {fid:.1f}')
    assert fid <= limit, (f'The FID of your saved generator is {fid:.1f}; level {level} needs at most {limit}. Train '
                          f'it again: all the epochs of max_epochs, with balanced learning rates (Task 2). The plot '
                          f'of the FID during the training shows the limits of the levels.')


# ---------------------------------------------------------------------------------------------------------------------
# The tests use this module as it is: its names cannot be changed from the notebook.

class _ReadOnlyModule(types.ModuleType):
    def __setattr__(self, name, value):
        raise AttributeError(f'{self.__name__} is read-only: the tests use it as it is.')

    def __delattr__(self, name):
        raise AttributeError(f'{self.__name__} is read-only: the tests use it as it is.')


if __name__ in sys.modules:
    sys.modules[__name__].__class__ = _ReadOnlyModule
