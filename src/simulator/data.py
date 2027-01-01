'''
simulator/data.py
MAT Deployment data parser.

Created: 2026-02-22
 Author: Maxence Morel Dierckx
'''
import sys
import numpy as np
import scipy.io as sio
from pathlib import Path


# Channel name -> (.mat variable, column). 'p' is 1-D so it has no column.
CHANNEL_SOURCE = {
    'ax': ('A', 0), 'ay': ('A', 1), 'az': ('A', 2),
    'mx': ('M', 0), 'my': ('M', 1), 'mz': ('M', 2),
    'p':  ('p', None),
}


class Data:
    '''The top-level list of deployments to simulate against.'''

    def __init__(self, data_path_str: str, inputs: list[str] | None = None,
                 sample_rate: float | None = None) -> None:
        '''Load the data path as a file or directory and populate batches.

        `inputs` is the binary's input contract (config.inputs). Only the .mat
        variables it actually needs are required, so a 4-channel pipeline is
        not blocked by a file without M, and a 7-channel one is not run against
        one silently.

        `sample_rate` is the config's rate. Nothing used to check it against
        the file's own fs, so a 10 Hz deployment would be simulated as though
        it were 5 Hz and every derived energy figure would be out by 2x.
        '''
        data_path = Path(data_path_str)
        if not data_path.is_absolute():
            data_path = Path.cwd() / data_path_str

        self.inputs = list(inputs) if inputs else ['ax', 'ay', 'az', 'p']
        self.sample_rate = sample_rate
        self.batches = []
        self.names = []
        
        if data_path.is_file():
            if data_path.suffix == '.mat':
                mat_file = self.load_mat_file(data_path)
                if not mat_file:
                    print(f'Data file {data_path}: unable to load.', file=sys.stderr)
                    sys.exit(1)

                errors = self.validate(mat_file)
                if not errors:
                    mat_file['_source'] = str(data_path).split('/')[-1]
                    self.check_sample_rate(mat_file, mat_file['_source'])
                    self.batches = [mat_file]
                else:
                    errors_str = '\n'.join(errors)
                    print(f'Data file {data_path} has errors:\n{errors_str}', file=sys.stderr)
                    sys.exit(1)
            else:
                print(f'Data file {data_path} is not a .mat file.', file=sys.stderr)
                sys.exit(1)

        elif data_path.is_dir():
            files = [file_path for file_path in data_path.rglob('*.mat')]
            if len(files) == 0:
                print(f'Data directory {data_path} does not contain any .mat files.', file=sys.stderr)
                sys.exit(1)
            else:
                for file in sorted(files):
                    mat_file = self.load_mat_file(file)
                    if not mat_file:
                        print(f'Data file {file}: unable to load.', file=sys.stderr)
                        if self._stop_here():
                            sys.exit(1)
                        continue

                    errors = self.validate(mat_file)
                    if not errors:
                        mat_file['_source'] = file.name
                        self.check_sample_rate(mat_file, file.name)
                        self.batches.append(mat_file)
                    else:
                        errors_str = '\n'.join(errors)
                        print(f'Data file {file} has errors:\n{errors_str}', file=sys.stderr)
                        if self._stop_here():
                            sys.exit(1)

                if not self.batches:
                    print(f'No usable .mat files in {data_path}.', file=sys.stderr)
                    sys.exit(1)

        else:
            print(f'Data path {data_path} not found.', file=sys.stderr)
            sys.exit(1)


    def __iter__(self):
        '''Return batches.'''
        return iter(self.batches)


    def __len__(self) -> int:
        '''Return the number of batches.'''
        return len(self.batches)


    def load_mat_file(self, path: Path) -> dict[str, np.ndarray] | None:
        '''Load a single mat file into a dict of variable to numpy arrays.'''
        try:
            data = sio.loadmat(path, squeeze_me=True)
            data = {k: v for k, v in data.items() if not k.startswith('__')}
            return data
        except ValueError as e:
            print(f'Data file {path} is not a valid MATLAB file: {e}', file=sys.stderr)
        except Exception as e:
            print(f'Unexpected error in load_mat_file: {e}', file=sys.stderr)
        return None


    @staticmethod
    def _stop_here() -> bool:
        '''Ask whether to abort, but only if someone is there to answer.

        A directory run under CI or a pipe used to hang on input() forever.
        Non-interactive runs skip the file and carry on.
        '''
        if not sys.stdin.isatty():
            print('  skipping (non-interactive).', file=sys.stderr)
            return False
        ignore = input('Ignore this file and continue? [Y/n] ')
        return ''.join(ignore.lower().split()) in ['n', 'no']


    def check_sample_rate(self, data: dict[str, np.ndarray], name: str) -> None:
        '''Warn when the file's own fs disagrees with the configured rate.

        Every derived figure (minimum frequency, energy per sample, power) is
        linear in sample_rate, so a 10 Hz file simulated as 5 Hz is wrong by
        exactly 2x with nothing to show for it.
        '''
        if self.sample_rate is None or 'fs' not in data:
            return
        try:
            fs = float(np.atleast_1d(data['fs']).flat[0])
        except (TypeError, ValueError):
            return
        if abs(fs - self.sample_rate) > 1e-6:
            print(f'Warning: {name} is {fs:g} Hz but the config says '
                  f'{self.sample_rate:g} Hz. Derived power scales with the '
                  f'configured rate, so it will be out by {fs / self.sample_rate:.3g}x.',
                  file=sys.stderr)


    def validate(self, data: dict[str, np.ndarray]) -> list[str]:
        '''Validate that a given mat file contains the necessary keys and shapes.

        Which 2-D variables are required depends on the binary's input
        contract: M is only needed when a magnetometer channel is listed.
        '''
        errors: list[str] = []
        data_lengths: dict[str, int] = {}

        needed = {CHANNEL_SOURCE[c][0] for c in self.inputs if c in CHANNEL_SOURCE}
        keys_1d = ['p', 'pitch', 'roll', 'head']
        keys_2d = sorted({'A', 'Aw'} | (needed - {'p'}))

        for key in keys_1d + keys_2d:

            if key not in data:
                errors.append(f'Missing variable {key}')

            else:
                shape = data[key].shape
                data_lengths[key] = shape[0]
                mode_data_length = max(set(data_lengths.values()), key=list(data_lengths.values()).count)

                if key in keys_1d:
                    if len(shape) != 1:
                        errors.append(f'Wrong shape {shape} for key {key}: expected ({mode_data_length},)')

                else:
                    if len(shape) != 2 or shape[-1] != 3:
                        errors.append(f'Wrong shape {shape} for key {key}: expected ({mode_data_length}, 3)')

        unique_data_lengths = set(data_lengths.values())
        if len(unique_data_lengths) != 1:
            errors.append(f'Inconsistent data lengths {unique_data_lengths}')

        return errors
