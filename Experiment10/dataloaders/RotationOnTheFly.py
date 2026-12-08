from ast import Dict
import torch
from torch.utils.data import Dataset
import math
import torch.nn.functional as F
from pathlib import Path
import sys
current_dir = Path(__file__).parent.parent.parent# Go up to RotationContrastive root
print(current_dir)
sys.path.append(str(current_dir))
from Experiment10.utils.OrientationScenarios import QuaternionHelpers



class RotationPredictionDataset(Dataset):
    """Dataset wrapper that emits (original, rotated, quaternion target)."""

    def __init__(self, base_dataset: Dataset, max_rotation_angle: float = 90.0, rotation_probability: float = 1.0, rotation_view: int = 1):
        self.base_dataset         = base_dataset
        self.max_rotation_angle   = max_rotation_angle
        self.rotation_probability = rotation_probability
        self.rotation_view       = rotation_view
        self.quat_helper          = QuaternionHelpers()

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        signal, label, participant_id = self.base_dataset[idx]
        if not isinstance(signal, torch.Tensor):
            signal = torch.tensor(signal, dtype=torch.float32)
        # Expect (T, C); add batch dim later in model
        if signal.dim() != 2:
            raise ValueError(f"Signal must be (T, C); got {tuple(signal.shape)}")

        device = signal.device
        should_rotate = torch.rand(1).item() < self.rotation_probability

        rotated_signals = []
        target_quaternions = []
        rotation_matrices = []

        if should_rotate:
            for _ in range(self.rotation_viewd):
                R = self.quat_helper.generate_random_rotation_matrices(1, self.max_rotation_angle, device=device)
                rotated = self.quat_helper.apply_rotation_to_signal(signal.unsqueeze(0), R).squeeze(0)
                rotated_signals.append(rotated)
        else:
            for _ in range(self.rotation_viewd):
                rotated_signals.append(None)

        # Ensure label is a tensor
        if not isinstance(label, torch.Tensor):
            label = torch.tensor(label, dtype=torch.long)

        return {
            'original_signal': signal,              # (T, C)
            'rotated_signals': rotated_signals,     # list of (T, C)
            'label': label,
            'participant_id': participant_id,
            'rotated': should_rotate
        }


class EpochRotatedDataset(Dataset):
    def __init__(self, base_dataset, probability = 1.0, max_rotation_angle=90.0, device="cpu", rotation_view: int = 1):
        self.quat_helper = QuaternionHelpers()
        self.max_rotation_angle = max_rotation_angle
        self.rotation_view = rotation_view
        self.rotation_probability = probability
        self.signals = []
        self.labels = []
        self.participant_ids = []

        for i in range(len(base_dataset)):
            window = base_dataset[i]
            signal = window.x
            label = window.y
            pid = window.p
            # normalize label (adapt dtype to your use case)
            if not isinstance(label, torch.Tensor):
                label = torch.tensor(label, dtype=torch.long)
            if not isinstance(signal, torch.Tensor):
                    signal = torch.tensor(signal, dtype=torch.float32)
            if signal.dim() != 2:
                raise ValueError(f"Signal must be (T, C); got {tuple(signal.shape)}")
            
            device = signal.device
            should_rotate = torch.rand(1).item() < self.rotation_probability
            self.signals.append(signal.to(device))
            self.labels.append(label)
            self.participant_ids.append(pid)
            signal = signal.transpose(1, 0 )  # (T, C)

            if should_rotate:
                for _ in range(self.rotation_view ):
                    R = self.quat_helper.generate_random_rotation_matrices(1, self.max_rotation_angle, device=device)
                    rotated = self.quat_helper.apply_rotation_to_signal(signal.unsqueeze(0), R).squeeze(0)
                    self.signals.append(rotated.transpose(1,0))
                    self.labels.append(label)
                    self.participant_ids.append(pid)
            
        # Shuffle signals/labels/participant_ids together to randomize order while keeping correspondence
        if len(self.signals) > 1:
            perm = torch.randperm(len(self.signals)).tolist()
            self.signals = [self.signals[i] for i in perm]
            self.labels = [self.labels[i] for i in perm]
            self.participant_ids = [self.participant_ids[i] for i in perm]
    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        return self.signals[idx], self.labels[idx], self.participant_ids[idx]


class VQVAEEpochRotatedDataset(Dataset):
    def __init__(self, base_dataset, probability = 1.0, max_rotation_angle=90.0, device="cpu", rotation_view: int = 1):
        self.quat_helper = QuaternionHelpers()
        self.max_rotation_angle = max_rotation_angle
        self.rotation_view = rotation_view
        self.rotation_probability = probability
        self.signals = []
        self.original = []
        self.labels = []
        self.participant_ids = []
        self.quaternion = []

        for i in range(len(base_dataset)):
            window = base_dataset[i]
            signal = window.x
            label = window.y
            pid = window.p
            # normalize label (adapt dtype to your use case)
            if not isinstance(label, torch.Tensor):
                label = torch.tensor(label, dtype=torch.long)
            if not isinstance(signal, torch.Tensor):
                    signal = torch.tensor(signal, dtype=torch.float32)
            if signal.dim() != 2:
                raise ValueError(f"Signal must be (T, C); got {tuple(signal.shape)}")
            
            device = signal.device
            should_rotate = torch.rand(1).item() < self.rotation_probability
            # self.signals.append(signal.to(device))
            # self.labels.append(label)
            # self.participant_ids.append(pid)
            signal = signal.transpose(1, 0 )  # (T, C)

            if should_rotate and self.rotation_probability != 0.0:
                for _ in range(self.rotation_view ):
                    R = self.quat_helper.generate_random_rotation_matrices(1, self.max_rotation_angle, device=device)
                    rotated = self.quat_helper.apply_rotation_to_signal(signal.unsqueeze(0), R).squeeze(0)
                    quaternion = self.quat_helper.rotation_matrix_to_quaternion(R=R)
                    quaternion_conjugate = self.quat_helper.quaternion_conjugate(quaternion)
                    self.original.append(signal)
                    self.signals.append(rotated.transpose(1,0))
                    self.labels.append(label)
                    self.participant_ids.append(pid)
                    self.quaternion.append(quaternion_conjugate)
            else:
                self.original.append(signal)
                self.signals.append(signal)
                self.labels.append(label)
                self.participant_ids.append(pid)
                self.quaternion.append(torch.Tensor([1.0,0.0,0.0,0.0]))
       
            
    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        return self.original[idx], self.signals[idx], self.labels[idx], self.participant_ids[idx], self.quaternion[idx]



class VQVAEEpochRotatedDataset(Dataset):
    def __init__(self, base_dataset, probability = 1.0, max_rotation_angle=90.0, device="cpu", rotation_view: int = 1):
        self.quat_helper = QuaternionHelpers()
        self.max_rotation_angle = max_rotation_angle
        self.rotation_view = rotation_view
        self.rotation_probability = probability
        self.signals = []
        self.original = []
        self.labels = []
        self.participant_ids = []
        self.quaternion = []

        for i in range(len(base_dataset)):
            window = base_dataset[i]
            signal = window.x
            label = window.y
            pid = window.p
            # normalize label (adapt dtype to your use case)
            if not isinstance(label, torch.Tensor):
                label = torch.tensor(label, dtype=torch.long)
            if not isinstance(signal, torch.Tensor):
                    signal = torch.tensor(signal, dtype=torch.float32)
            if signal.dim() != 2:
                raise ValueError(f"Signal must be (T, C); got {tuple(signal.shape)}")
            
            device = signal.device
            should_rotate = torch.rand(1).item() < self.rotation_probability
            # self.signals.append(signal.to(device))
            # self.labels.append(label)
            # self.participant_ids.append(pid)
            signal = signal.transpose(1, 0 )  # (T, C)

            if should_rotate and self.rotation_probability != 0.0:
                for _ in range(self.rotation_view ):
                    R = self.quat_helper.generate_random_rotation_matrices(1, self.max_rotation_angle, device=device)
                    rotated = self.quat_helper.apply_rotation_to_signal(signal.unsqueeze(0), R).squeeze(0)
                    quaternion = self.quat_helper.rotation_matrix_to_quaternion(R=R)
                    quaternion_conjugate = self.quat_helper.quaternion_conjugate(quaternion)
                    self.original.append(signal)
                    self.signals.append(rotated.transpose(1,0))
                    self.labels.append(label)
                    self.participant_ids.append(pid)
                    self.quaternion.append(quaternion_conjugate)
            else:
                self.original.append(signal)
                self.signals.append(signal)
                self.labels.append(label)
                self.participant_ids.append(pid)
                self.quaternion.append(torch.Tensor([1.0,0.0,0.0,0.0]))
            
    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        return self.original[idx], self.signals[idx], self.labels[idx], self.participant_ids[idx], self.quaternion[idx]


class EpochRotatedDatasetSupervised(Dataset):
    def __init__(self, base_dataset, probability = 1.0, max_rotation_angle=90.0, device="cpu", rotation_view: int = 1, seed: int = 42):
        self.quat_helper = QuaternionHelpers()
        self.max_rotation_angle = max_rotation_angle
        self.rotation_view = rotation_view
        self.rotation_probability = probability
        self.signals = []
        self.original = []
        self.labels = []
        self.participant_ids = []
        self.quaternion = []

        for i in range(len(base_dataset)):
            window = base_dataset[i]
            signal = window.x
            label = window.y
            pid = window.p
            # normalize label (adapt dtype to your use case)
            if not isinstance(label, torch.Tensor):
                label = torch.tensor(label, dtype=torch.long)
            if not isinstance(signal, torch.Tensor):
                    signal = torch.tensor(signal, dtype=torch.float32)
            if signal.dim() != 2:
                raise ValueError(f"Signal must be (T, C); got {tuple(signal.shape)}")
            
            device = signal.device
            should_rotate = torch.rand(1).item() < self.rotation_probability
            self.signals.append(signal.to(device))
            self.labels.append(label)
            self.participant_ids.append(pid)
            signal = signal.transpose(1, 0 )  # (T, C)

            if should_rotate:
                for _ in range(self.rotation_view ):
                    R = self.quat_helper.generate_random_rotation_matrices(1, self.max_rotation_angle, device=device)
                    rotated = self.quat_helper.apply_rotation_to_signal(signal.unsqueeze(0), R).squeeze(0)
                    self.signals.append(rotated.transpose(1,0))
                    self.labels.append(label)
                    self.participant_ids.append(pid)

             # Shuffle all parallel lists while preserving alignment
            if len(self.signals) > 1:
                torch.manual_seed(seed)
                perm = torch.randperm(len(self.signals)).tolist()
                self.signals = [self.signals[i] for i in perm]
                self.labels = [self.labels[i] for i in perm]
                self.participant_ids = [self.participant_ids[i] for i in perm]
            


    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        return self.signals[idx], self.labels[idx], self.participant_ids[idx]



import torch
from torch.utils.data import Dataset

import torch
from torch.utils.data import Dataset

class EpochRotatedDatasetSupervisedOnTheFly(Dataset):
    def __init__(
        self,
        base_dataset,
        probability: float = 1.0,
        max_rotation_angle: float = 180.0,
        rotation_view: int = 1,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.base_dataset = base_dataset      # 🔑 keep original dataset here
        self.quat_helper = QuaternionHelpers()
        self.max_rotation_angle = max_rotation_angle
        self.rotation_view = int(rotation_view)
        self.rotation_probability = probability
        self.device = device

        self.n_base = len(base_dataset)
        if self.n_base == 0:
            raise ValueError("base_dataset is empty, len(base_dataset) == 0")

        # optional generator, mainly useful if you want reproducibility
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)

    def __len__(self):
        # logical length = N * number of views
        return self.n_base * self.rotation_view

    def _to_tensors(self, signal, label):
        if not isinstance(signal, torch.Tensor):
            signal = torch.tensor(signal, dtype=torch.float32)
        if not isinstance(label, torch.Tensor):
            label = torch.tensor(label, dtype=torch.long)
        return signal, label

    def __getitem__(self, idx):
        # map global idx -> (base_idx, view_idx)
        base_idx = idx % self.n_base
        view_idx = idx // self.n_base   # 0 .. rotation_view-1

        window = self.base_dataset[base_idx]
        signal = window.x
        label = window.y
        pid    = window.p

        signal, label = self._to_tensors(signal, label)

        # avoid modifying underlying storage (numpy / shared tensors)
        signal = signal.clone()

        if signal.dim() != 2:
            raise ValueError(f"Signal must be (T, C); got {tuple(signal.shape)}")

        # view_idx == 0 -> original (no rotation)
        # view_idx > 0  -> candidate for rotation
        should_rotate = False
        if view_idx > 0:
            # optional: you can also choose to ALWAYS rotate these views
            should_rotate = torch.rand(1, generator=self.generator).item() < self.rotation_probability


        if should_rotate:
            signal = signal.transpose(1,0)
            # generate a rotation matrix ON THE FLY
            R = self.quat_helper.generate_random_rotation_matrices(
                1,
                self.max_rotation_angle,
                device=signal.device,
            )
            # assume signal is (T, C) and helper expects (B, T, C)
            rotated = self.quat_helper.apply_rotation_to_signal_1(
                signal.unsqueeze(0), R
            ).squeeze(0)

            # keep your previous convention if your model expects (C, T)
            signal = rotated.transpose(1, 0)

        return signal, label, pid

class EpochRotatedDatasetSupervisedOnTheFly_Ours(Dataset):
    def __init__(
        self,
        base_dataset,
        probability: float = 1.0,
        max_rotation_angle: float = 180.0,
        rotation_view: int = 1,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.base_dataset = base_dataset      # 🔑 keep original dataset here
        self.quat_helper = QuaternionHelpers()
        self.max_rotation_angle = max_rotation_angle
        self.rotation_view = int(rotation_view) + 1
        self.rotation_probability = probability
        self.device = device

        self.n_base = len(base_dataset)
        if self.n_base == 0:
            raise ValueError("base_dataset is empty, len(base_dataset) == 0")

        # optional generator, mainly useful if you want reproducibility
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)

    def __len__(self):
        # logical length = N * number of views
        return self.n_base * self.rotation_view

    def _to_tensors(self, signal, label):
        if not isinstance(signal, torch.Tensor):
            signal = torch.tensor(signal, dtype=torch.float32)
        if not isinstance(label, torch.Tensor):
            label = torch.tensor(label, dtype=torch.long)
        return signal, label

    def __getitem__(self, idx):
        # map global idx -> (base_idx, view_idx)
        base_idx = idx % self.n_base
        view_idx = idx // self.n_base   # 0 .. rotation_view-1

        window = self.base_dataset[base_idx]
        signal = window.x
        label = window.y
        pid    = window.p

        signal, label = self._to_tensors(signal, label)

        # avoid modifying underlying storage (numpy / shared tensors)
        signal = signal.clone()

        if signal.dim() != 2:
            raise ValueError(f"Signal must be (T, C); got {tuple(signal.shape)}")

        # view_idx == 0 -> original (no rotation)
        # view_idx > 0  -> candidate for rotation
        should_rotate = False
        if view_idx > 0:
            # optional: you can also choose to ALWAYS rotate these views
            should_rotate = torch.rand(1, generator=self.generator).item() < self.rotation_probability

        original_signal = signal.clone()

        if should_rotate:
            signal = signal.transpose(1,0)
            # generate a rotation matrix ON THE FLY
            R = self.quat_helper.generate_random_rotation_matrices(
                1,
                self.max_rotation_angle,
                device=signal.device,
            )
            # assume signal is (T, C) and helper expects (B, T, C)
            rotated = self.quat_helper.apply_rotation_to_signal_1(
                signal.unsqueeze(0), R
            ).squeeze(0)

            # keep your previous convention if your model expects (C, T)
            signal = rotated.transpose(1, 0)
            quaternion = self.quat_helper.rotation_matrix_to_quaternion(R=R)
            quaternion_conjugate = self.quat_helper.quaternion_conjugate(quaternion)
        else:
            R = torch.eye(3).unsqueeze(0).to(signal.device)  # No rotation
            signal = signal
            quaternion = self.quat_helper.rotation_matrix_to_quaternion(R=R)
            quaternion_conjugate = self.quat_helper.quaternion_conjugate(quaternion)

        return original_signal, signal, quaternion_conjugate, label, pid



class EpochRotatedDatasetSupervisedOnTheFly_MAE(Dataset):
    def __init__(
        self,
        base_dataset,
        probability: float = 1.0,
        max_rotation_angle: float = 180.0,
        rotation_view: int = 1,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.base_dataset = base_dataset      # 🔑 keep original dataset here
        self.quat_helper = QuaternionHelpers()
        self.max_rotation_angle = max_rotation_angle
        self.rotation_view = int(rotation_view) + 1
        self.rotation_probability = probability
        self.device = device

        self.n_base = len(base_dataset)
        if self.n_base == 0:
            raise ValueError("base_dataset is empty, len(base_dataset) == 0")

        # optional generator, mainly useful if you want reproducibility
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)

    def __len__(self):
        # logical length = N * number of views
        return self.n_base * self.rotation_view

    def _to_tensors(self, signal, label):
        if not isinstance(signal, torch.Tensor):
            signal = torch.tensor(signal, dtype=torch.float32)
        if not isinstance(label, torch.Tensor):
            label = torch.tensor(label, dtype=torch.long)
        return signal, label

    def __getitem__(self, idx):
        # map global idx -> (base_idx, view_idx)
        base_idx = idx % self.n_base
        view_idx = idx // self.n_base   # 0 .. rotation_view-1

        window = self.base_dataset[base_idx]
        signal = window.x
        label = window.y
        pid    = window.p

        signal, label = self._to_tensors(signal, label)

        # avoid modifying underlying storage (numpy / shared tensors)
        signal = signal.clone()

        if signal.dim() != 2:
            raise ValueError(f"Signal must be (T, C); got {tuple(signal.shape)}")

        # view_idx == 0 -> original (no rotation)
        # view_idx > 0  -> candidate for rotation
        should_rotate = False
        if view_idx > 0:
            # optional: you can also choose to ALWAYS rotate these views
            should_rotate = torch.rand(1, generator=self.generator).item() < self.rotation_probability

        original_signal = signal.clone()

        if should_rotate:
            signal = signal.transpose(1,0)
            # generate a rotation matrix ON THE FLY
            R = self.quat_helper.generate_random_rotation_matrices(
                1,
                self.max_rotation_angle,
                device=signal.device,
            )
            # assume signal is (T, C) and helper expects (B, T, C)
            rotated = self.quat_helper.apply_rotation_to_signal_1(
                signal.unsqueeze(0), R
            ).squeeze(0)

            # keep your previous convention if your model expects (C, T)
            signal = rotated.transpose(1, 0)
            quaternion = self.quat_helper.rotation_matrix_to_quaternion(R=R)
            quaternion_conjugate = self.quat_helper.quaternion_conjugate(quaternion)
        else:
            R = torch.eye(3).unsqueeze(0).to(signal.device)  # No rotation
            signal = signal
            quaternion = self.quat_helper.rotation_matrix_to_quaternion(R=R)
            quaternion_conjugate = self.quat_helper.quaternion_conjugate(quaternion)

        return signal, label, pid
    
    
class EpochRotatedDatasetSupervisedOnTheFly_MAEOurs_1(Dataset):
    def __init__(
        self,
        base_dataset,
        probability: float = 1.0,
        max_rotation_angle: float = 180.0,
        rotation_view: int = 1,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.base_dataset = base_dataset      # 🔑 keep original dataset here
        self.quat_helper = QuaternionHelpers()
        self.max_rotation_angle = max_rotation_angle
        self.rotation_view = int(rotation_view) + 1
        self.rotation_probability = probability
        self.device = device

        self.n_base = len(base_dataset)
        if self.n_base == 0:
            raise ValueError("base_dataset is empty, len(base_dataset) == 0")

        # optional generator, mainly useful if you want reproducibility
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)

    def __len__(self):
        # logical length = N * number of views
        return self.n_base * self.rotation_view

    def _to_tensors(self, signal, label):
        if not isinstance(signal, torch.Tensor):
            signal = torch.tensor(signal, dtype=torch.float32)
        if not isinstance(label, torch.Tensor):
            label = torch.tensor(label, dtype=torch.long)
        return signal, label

    def __getitem__(self, idx):
        # map global idx -> (base_idx, view_idx)
        base_idx = idx % self.n_base
        view_idx = idx // self.n_base   # 0 .. rotation_view-1

        window = self.base_dataset[base_idx]
        signal = window.x
        label = window.y
        pid    = window.p

        signal, label = self._to_tensors(signal, label)

        # avoid modifying underlying storage (numpy / shared tensors)
        signal = signal.clone()

        if signal.dim() != 2:
            raise ValueError(f"Signal must be (T, C); got {tuple(signal.shape)}")

        # view_idx == 0 -> original (no rotation)
        # view_idx > 0  -> candidate for rotation
        should_rotate = False
        if view_idx > 0:
            # optional: you can also choose to ALWAYS rotate these views
            should_rotate = torch.rand(1, generator=self.generator).item() < self.rotation_probability

        original_signal = signal.clone()

        if should_rotate:
            signal = signal.transpose(1,0)
            # generate a rotation matrix ON THE FLY
            R = self.quat_helper.generate_random_rotation_matrices(
                1,
                self.max_rotation_angle,
                device=signal.device,
            )
            # assume signal is (T, C) and helper expects (B, T, C)
            rotated = self.quat_helper.apply_rotation_to_signal_1(
                signal.unsqueeze(0), R
            ).squeeze(0)

            # keep your previous convention if your model expects (C, T)
            signal = rotated.transpose(1, 0)
            quaternion = self.quat_helper.rotation_matrix_to_quaternion(R=R)
            quaternion_conjugate = self.quat_helper.quaternion_conjugate(quaternion)
        else:
            R = torch.eye(3).unsqueeze(0).to(signal.device)  # No rotation
            signal = signal
            quaternion = self.quat_helper.rotation_matrix_to_quaternion(R=R)
            quaternion_conjugate = quaternion

        return original_signal, signal, quaternion_conjugate, label, pid
   
    

class EpochRotatedDatasetSupervisedOnTheFly_MAEOurs(Dataset):
    def __init__(
        self,
        base_dataset,
        probability: float = 1.0,
        max_rotation_angle: float = 180.0,
        rotation_view: int = 1,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.base_dataset = base_dataset      # 🔑 keep original dataset here
        self.quat_helper = QuaternionHelpers()
        self.max_rotation_angle = max_rotation_angle
        self.rotation_view = int(rotation_view) + 1
        self.rotation_probability = probability
        self.device = device

        self.n_base = len(base_dataset)
        if self.n_base == 0:
            raise ValueError("base_dataset is empty, len(base_dataset) == 0")

        # optional generator, mainly useful if you want reproducibility
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)

    def __len__(self):
        # logical length = N * number of views
        return self.n_base * self.rotation_view

    def _to_tensors(self, signal, label):
        if not isinstance(signal, torch.Tensor):
            signal = torch.tensor(signal, dtype=torch.float32)
        if not isinstance(label, torch.Tensor):
            label = torch.tensor(label, dtype=torch.long)
        return signal, label

    def __getitem__(self, idx):
        # map global idx -> (base_idx, view_idx)
        base_idx = idx % self.n_base
        view_idx = idx // self.n_base   # 0 .. rotation_view-1

        window = self.base_dataset[base_idx]
        signal = window.x
        label = window.y
        pid    = window.p

        signal, label = self._to_tensors(signal, label)

        # avoid modifying underlying storage (numpy / shared tensors)
        signal = signal.clone()

        if signal.dim() != 2:
            raise ValueError(f"Signal must be (T, C); got {tuple(signal.shape)}")

        # view_idx == 0 -> original (no rotation)
        # view_idx > 0  -> candidate for rotation
        should_rotate = False
        
        # optional: you can also choose to ALWAYS rotate these views
        should_rotate = torch.rand(1, generator=self.generator).item() < self.rotation_probability

        original_signal = signal.clone()

        if should_rotate:
            signal = signal.transpose(1,0)
            # generate a rotation matrix ON THE FLY
            R = self.quat_helper.generate_random_rotation_matrices(
                1,
                self.max_rotation_angle,
                device=signal.device,
            )
            # assume signal is (T, C) and helper expects (B, T, C)
            rotated = self.quat_helper.apply_rotation_to_signal_1(
                signal.unsqueeze(0), R
            ).squeeze(0)

            # keep your previous convention if your model expects (C, T)
            signal = rotated.transpose(1, 0)
            quaternion = self.quat_helper.rotation_matrix_to_quaternion(R=R)
            quaternion_conjugate = self.quat_helper.quaternion_conjugate(quaternion)
        else:
            R = torch.eye(3).unsqueeze(0).to(signal.device)  # No rotation
            signal = signal
            quaternion = self.quat_helper.rotation_matrix_to_quaternion(R=R)
            quaternion_conjugate = self.quat_helper.quaternion_conjugate(quaternion)

        return original_signal, signal, quaternion_conjugate, label, pid




class EpochRotatedDatasetSupervisedOnTheFly_MAEOurs_Views(Dataset):
    def __init__(
        self,
        base_dataset,
        probability: float = 1.0,
        max_rotation_angle: float = 180.0,
        rotation_view: int = 1,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.base_dataset = base_dataset      # 🔑 keep original dataset here
        self.quat_helper = QuaternionHelpers()
        self.max_rotation_angle = max_rotation_angle
        self.rotation_view = int(rotation_view) + 1
        self.rotation_probability = probability
        self.device = device

        self.n_base = len(base_dataset)
        if self.n_base == 0:
            raise ValueError("base_dataset is empty, len(base_dataset) == 0")

        # optional generator, mainly useful if you want reproducibility
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)

    def __len__(self):
        # logical length = N * number of views
        return self.n_base

    def _to_tensors(self, signal, label):
        if not isinstance(signal, torch.Tensor):
            signal = torch.tensor(signal, dtype=torch.float32)
        if not isinstance(label, torch.Tensor):
            label = torch.tensor(label, dtype=torch.long)
        return signal, label

    def __getitem__(self, idx):
        # map global idx -> (base_idx, view_idx)
        base_idx = idx
        view_idx = idx 

        window = self.base_dataset[base_idx]
        signal = window.x
        label = window.y
        pid    = window.p

        signal, label = self._to_tensors(signal, label)

        # avoid modifying underlying storage (numpy / shared tensors)

        if signal.dim() != 2:
            raise ValueError(f"Signal must be (T, C); got {tuple(signal.shape)}")

        # view_idx == 0 -> original (no rotation)
        # view_idx > 0  -> candidate for rotation

        views = {}
        original_signal = signal.clone()
        
        
        
        for v in range(self.rotation_view):
            rotated_signal = signal.clone() 
            our_signal = rotated_signal.transpose(1,0)
            # generate a rotation matrix ON THE FLY
            R = self.quat_helper.generate_random_rotation_matrices(
                1,
                self.max_rotation_angle,
                device=signal.device,
            )
            # assume signal is (T, C) and helper expects (B, T, C)
            rotated = self.quat_helper.apply_rotation_to_signal_1(
                our_signal.unsqueeze(0), R
            ).squeeze(0)

            # keep your previous convention if your model expects (C, T)
            our_signal = rotated.transpose(1, 0)
            quaternion = self.quat_helper.rotation_matrix_to_quaternion(R=R)
            quaternion_conjugate = self.quat_helper.quaternion_conjugate(quaternion)
            # print(f"The our_signal {our_signal.shape}")
            views[f'view_{v}'] = our_signal
        # print(f"The original signal {original_signal.shape}")


        return original_signal, views, quaternion_conjugate, label, pid




from torch.utils.data import Dataset


class SIMCLR_Dataloader(Dataset):
    def __init__(
        self,
        base_dataset,
        max_rotation_angle: float = 90.0,
        rotation_view: int = 1,
        transform_fns: dict = {},
        device: str = "cpu",
        seed: int = 42,
    ):
        self.base_dataset = base_dataset      # 🔑 keep original dataset here
        self.quat_helper = QuaternionHelpers()
        self.max_rotation_angle = max_rotation_angle
        self.rotation_view = int(rotation_view)
        self.device = device
        self.transform_fns = transform_fns

        self.n_base = len(base_dataset)
        if self.n_base == 0:
            raise ValueError("base_dataset is empty, len(base_dataset) == 0")

    def __len__(self):
        # logical length = N * number of views
        return self.n_base

    def _to_tensors(self, signal, label):
        if not isinstance(signal, torch.Tensor):
            signal = torch.tensor(signal, dtype=torch.float32)
        if not isinstance(label, torch.Tensor):
            label = torch.tensor(label, dtype=torch.long)
        return signal, label

    def __getitem__(self, idx):
        base_idx = idx

        window = self.base_dataset[base_idx]
        signal = window.x
        label  = window.y
        pid    = window.p

        signal, label = self._to_tensors(signal, label)



        transform_names = list(self.transform_fns.keys())
        transformed_signals = []
        for view in range(self.rotation_view):
            selected_transforms = torch.randperm(len(self.transform_fns))[0].tolist()
            transform_name      = transform_names[selected_transforms]
            transform_fn        = self.transform_fns[transform_name]
            transformed_signal  = transform_fn(signal.clone())
            transformed_signals.append(transformed_signal)

        return transformed_signals, label, pid



def collate_simclr(batch):
    """
    Collate function for SIMCLR_Dataloader.

    Args:
        batch: list of elements from SIMCLR_Dataloader.__getitem__.
               Each element is (sample, label, pid) where:
                    sample["original"]: (C, T)
                    sample["views"]: list of length V, each (C,T)

    Returns:
        batch_dict with:
            original: (B, C, T)
            views:    (B, V, C, T)
            label:    (B,)
            pid:      (B,)
    """
    # batch is a list of (sample, label, pid)
    B = len(batch)

    # infer number of views (V) from the first sample
    first_sample, _, _ = batch[0]
    V = len(first_sample["views"])

    assert first_sample["original"].shape[1] == 128

    originals_list = []
    # views[v] will be a list of B tensors (C, T)
    views_per_v = [[] for _ in range(V)]
    labels_list = []
    pids_list = []

    for sample, label, pid in batch:
        original = sample["original"]           # (C, T)
        view_list = sample["views"]            # list length V, each (C, T)

        # Store original
        originals_list.append(original)        # (C, T)

        # Store views grouped by view index
        for v in range(V):
            views_per_v[v].append(view_list[v])

        # Store labels and pids
        labels_list.append(label)
        pids_list.append(pid)

    # Stack originals: list of B x (c, t) -> (B, c, t)
    originals = torch.stack(originals_list, dim=0)   # (B, c, t)
    # Convert to (B, C, T) for Conv1d

    # Stack each view separately, then combine into (B, V, C, T)
    views_stacked = []
    for v in range(V):
        # list of B x (T, C) -> (B, C, T)
        v_tensor = torch.stack(views_per_v[v], dim=0)
        # -> (B, C, T)
        views_stacked.append(v_tensor)

    # (V, B, C, T) -> (B, V, C, T)
    views = torch.stack(views_stacked, dim=1)

    batch_dict = {
        "original": originals,  # (B, C, T)
        "views": views,         # (B, V, C, T)
    }
    return batch_dict
   

class MultiTaskAugmentationDatasetOriginal(Dataset):
    """
    Dataset wrapper that emits a dict of transformed signals for multi-task augmentation prediction.

    Each sample is a dict mapping transform name -> transformed signal (C, T).

    Args:
        base_dataset: Dataset yielding (signal, label, participant_id)
        transform_fns: dict mapping transform name -> function(signal) that applies the transform
    """
    def __init__(self, base_dataset, transform_fns, n_views=1):
        self.base_dataset = base_dataset
        self.transform_fns = transform_fns
        self.transform_names = list(transform_fns.keys())
        self.n_views = n_views

        # build containers: one dataset per "task" (= transform name)
        self.task_datasets = {name: [] for name in self.transform_fns.keys()}

        for window in base_dataset:
            signal = window.x
            label = window.y
            pid = window.p

            if not isinstance(signal, torch.Tensor):
                signal = torch.tensor(signal, dtype=torch.float32)
            if signal.dim() != 2:
                raise ValueError(f"Signal must be (C, T); got {tuple(signal.shape)}")

            # generate n_views stochastic variants per transform (if your transforms are stochastic)
            for v in range(self.n_views):
                for task_name, fn in self.transform_fns.items():
                    transformed = fn(signal.clone())

                    if not isinstance(transformed, torch.Tensor):
                        raise ValueError(f"Transform '{task_name}' did not return a Tensor.")
                    if transformed.shape != signal.shape:
                        raise ValueError(
                            f"Transform '{task_name}' returned shape {tuple(transformed.shape)}, "
                            f"expected {tuple(signal.shape)}."
                        )

                    sample = {
                        "original": signal,         # keep original
                        "transformed": transformed, # task-specific view
                        "task": task_name,
                        "view_id": v,
                    }

                    # store under its task
                    self.task_datasets[task_name].append((sample, label, pid))
        self.index_map = []
        for task_name, samples in self.task_datasets.items():
            for local_idx in range(len(samples)):
                self.index_map.append((task_name, local_idx))

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        """
        Returns:
            sample_dict: dict[str, Tensor] with keys "original" and each transform name,
                         each tensor of shape (C, T)
            label:       original label from base_dataset (can be ignored in self-supervised pretraining)
            pid:         participant id from base_dataset
        """
        sample_dict, label, pid = self.new_dataset[idx]
        return sample_dict, label, pid


import torch
from torch.utils.data import Dataset
from collections import defaultdict

import torch
from torch.utils.data import Dataset
from collections import defaultdict

class MultiTaskAugmentationDatasetNew(Dataset):
    """
    Each stored item corresponds to ONE task (transform) and ONE example.
    Examples are either:
      - original (y_bin=0)
      - transformed (y_bin=1)

    __getitem__ returns: (x, y_bin, base_label, pid, task_name)
      x: (C,T)
      y_bin: scalar 0/1 (float) for BCEWithLogitsLoss
    """
    def __init__(self, base_dataset, transform_fns, n_views=1):
        self.base_dataset = base_dataset
        self.transform_fns = transform_fns
        self.transform_names = list(transform_fns.keys())
        self.n_views = n_views

        # one list per task
        self.task_datasets = {name: [] for name in self.transform_names}

        for window in base_dataset:
            signal = window.x
            base_label = window.y
            pid = window.p

            if not isinstance(signal, torch.Tensor):
                signal = torch.tensor(signal, dtype=torch.float32)
            if signal.dim() != 2:
                raise ValueError(f"Signal must be (C, T); got {tuple(signal.shape)}")

            for v in range(self.n_views):
                for task_name, fn in self.transform_fns.items():
                    x_orig = signal.clone()
                    x_aug = fn(signal.clone())

                    if not isinstance(x_aug, torch.Tensor):
                        raise ValueError(f"Transform '{task_name}' did not return a Tensor.")
                    if x_aug.shape != x_orig.shape:
                        raise ValueError(
                            f"Transform '{task_name}' returned shape {tuple(x_aug.shape)}, "
                            f"expected {tuple(x_orig.shape)}."
                        )

                    # store BOTH as separate items in the task list
                    # (x, y_bin, base_label, pid, view_id)
                    self.task_datasets[task_name].append((x_orig, 0.0, base_label, pid, v))
                    self.task_datasets[task_name].append((x_aug,  1.0, base_label, pid, v))

        # global index mapping: idx -> (task_name, local_idx)
        self.index_map = []
        for task_name, samples in self.task_datasets.items():
            for local_idx in range(len(samples)):
                self.index_map.append((task_name, local_idx))

        # reverse map: task_name -> list of global indices (for task-based samplers)
        self.task_to_global_indices = defaultdict(list)
        for global_idx, (task_name, _) in enumerate(self.index_map):
            self.task_to_global_indices[task_name].append(global_idx)

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        task_name, local_idx = self.index_map[idx]
        x, y_bin, base_label, pid, view_id = self.task_datasets[task_name][local_idx]
        return x, y_bin, base_label, pid, task_name, view_id


import random
from torch.utils.data import Sampler
class ExhaustivePerTaskBatchSampler(Sampler):
    """
    Each yielded batch contains up to `m` samples from each task (no replacement).
    Iterates until ALL tasks are exhausted.

    If drop_last=False: last chunk per task can be < m.
    If drop_last=True:  remainder (< m) per task is dropped.
    """
    def __init__(self, task_to_global_indices, m=512, shuffle=True, drop_last=False):
        self.task_to_global_indices = {k: list(v) for k, v in task_to_global_indices.items()}
        self.tasks = list(self.task_to_global_indices.keys())
        self.m = m
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __iter__(self):
        per_task = {}
        ptr = {}

        for t in self.tasks:
            idxs = self.task_to_global_indices[t].copy()
            if self.shuffle:
                random.shuffle(idxs)
            per_task[t] = idxs
            ptr[t] = 0

        # keep going until all tasks are exhausted
        while True:
            batch = []
            any_added = False

            for t in self.tasks:
                start = ptr[t]
                n = len(per_task[t])
                remaining = n - start
                if remaining <= 0:
                    continue

                if remaining >= self.m:
                    take = self.m
                else:
                    take = 0 if self.drop_last else remaining

                if take > 0:
                    batch.extend(per_task[t][start:start + take])
                    ptr[t] += take
                    any_added = True

            if not any_added:
                break

            yield batch

    def __len__(self):
        # number of iterations is governed by the "longest" task
        sizes = [len(self.task_to_global_indices[t]) for t in self.tasks]
        if self.drop_last:
            return max((s // self.m) for s in sizes) if sizes else 0
        return max((math.ceil(s / self.m) for s in sizes), default=0)
from collections import defaultdict
import torch

def collate_by_task(batch):
    # batch items: (x, y_bin, base_label, pid, task_name, view_id)
    out = defaultdict(lambda: {"x": [], "y": [], "base_label": [], "pid": [], "view_id": []})

    for x, y_bin, base_label, pid, task, view_id in batch:
        out[task]["x"].append(x)
        out[task]["y"].append(y_bin)
        out[task]["base_label"].append(base_label)
        out[task]["pid"].append(pid)
        out[task]["view_id"].append(view_id)

    for task in out:
        out[task]["x"] = torch.stack(out[task]["x"], dim=0)                 # (b,C,T)
        out[task]["y"] = torch.tensor(out[task]["y"], dtype=torch.float32).unsqueeze(1)  # (b,1)
        out[task]["base_label"] = torch.as_tensor(out[task]["base_label"])
        # pid/view_id can stay as python lists (fine)

    return dict(out)


def multitask_augmentation_collate_fn(batch):
    """
    Collate function for MultiTaskAugmentationDatasetOriginal.

    Args:
        batch: list of (sample_dict, label, pid), where
            sample_dict: dict[str, Tensor] with shape (C, T) per key.

    Returns:
        x_dict: dict[str, Tensor] with shape (B, C, T) per key
        labels: Tensor of shape (B,)  (or whatever type your labels are)
        pids:   list (or Tensor) of participant ids
    """
    # batch[0] = (sample_dict, label, pid)
    sample_dict0, _, _ = batch[0]
    transform_names = list(sample_dict0.keys())  # e.g. ["original", "rotation", "jitter", ...]

    # Stack per-transform into (B, C, T)
    x_dict = {}
    for name in transform_names:
        x_dict[name] = torch.stack(
            [sample_dict[name] for sample_dict, _, _ in batch],
            dim=0  # (B, C, T)
        )

    # Stack labels (if you don't need them, you can ignore in training loop)
    labels = torch.tensor([label for _, label, _ in batch])

    # PIDs you may want as list (could also tensor-ize if numeric)
    pids = [pid for _, _, pid in batch]

    return x_dict, labels, pids




class STMAE_Dataset(Dataset):
    """ Load sentence pair (sequential or random order) from corpus """
    def __init__(
        self,
        base_dataset,
        probability: float = 1.0,
        max_rotation_angle: float = 90.0,
        rotation_view: int = 1,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.base_dataset = base_dataset      # 🔑 keep original dataset here
        self.quat_helper = QuaternionHelpers()
        self.max_rotation_angle = max_rotation_angle
        self.rotation_view = int(rotation_view)
        self.rotation_probability = probability
        self.device = device

        self.n_base = len(base_dataset)
        if self.n_base == 0:
            raise ValueError("base_dataset is empty, len(base_dataset) == 0")

        # optional generator, mainly useful if you want reproducibility
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)

    def __len__(self):
        # logical length = N * number of views
        return self.n_base * self.rotation_view

    def _to_tensors(self, signal, label):
        if not isinstance(signal, torch.Tensor):
            signal = torch.tensor(signal, dtype=torch.float32)
        if not isinstance(label, torch.Tensor):
            label = torch.tensor(label, dtype=torch.long)
        return signal, label

    def __getitem__(self, idx):
        # map global idx -> (base_idx, view_idx)
        base_idx = idx % self.n_base
        view_idx = idx // self.n_base   # 0 .. rotation_view-1

        window = self.base_dataset[base_idx]
        signal = window.x
        label = window.y
        pid    = window.p

        signal, label = self._to_tensors(signal, label)

        # avoid modifying underlying storage (numpy / shared tensors)
        signal = signal.clone()

        if signal.dim() != 2:
            raise ValueError(f"Signal must be (T, C); got {tuple(signal.shape)}")

        # view_idx == 0 -> original (no rotation)
        # view_idx > 0  -> candidate for rotation
        should_rotate = False
        if view_idx > 0:
            # optional: you can also choose to ALWAYS rotate these views
            should_rotate = torch.rand(1, generator=self.generator).item() < self.rotation_probability


        if should_rotate:
            signal = signal.transpose(1,0)
            # generate a rotation matrix ON THE FLY
            R = self.quat_helper.generate_random_rotation_matrices(
                1,
                self.max_rotation_angle,
                device=signal.device,
            )
            # assume signal is (T, C) and helper expects (B, T, C)
            rotated = self.quat_helper.apply_rotation_to_signal_1(
                signal.unsqueeze(0), R
            ).squeeze(0)

            # keep your previous convention if your model expects (C, T)
            signal = rotated.transpose(1, 0)

        return signal, label, pid
    







######################################################################################################
######################################################################################################
######################################################################################################


class Dataloader_BYOL_AllAugmentation(Dataset):
    def __init__(
        self,
        base_dataset,
        max_rotation_angle: float = 180.0,
        rotation_view: int = 1,
        transform_fns: Dict = {},
        device: str = "cpu",
        seed: int = 42,
    ):
        self.base_dataset = base_dataset      # 🔑 keep original dataset here
        self.quat_helper = QuaternionHelpers()
        self.max_rotation_angle = max_rotation_angle
        self.rotation_view = int(rotation_view)
        self.device = device
        self.transform_fns = transform_fns

        self.n_base = len(base_dataset)
        if self.n_base == 0:
            raise ValueError("base_dataset is empty, len(base_dataset) == 0")
        
        if self.transform_fns == {}:
            raise ValueError("transform_fns is empty, please provide augmentation functions")

        if self.rotation_view < 2:
            raise ValueError("We need at least 2 views for BYOL")
    

    def __len__(self):
        return self.n_base

    def _to_tensors(self, signal, label):
        if not isinstance(signal, torch.Tensor):
            signal = torch.tensor(signal, dtype=torch.float32)
        if not isinstance(label, torch.Tensor):
            label = torch.tensor(label, dtype=torch.long)
        return signal, label

    def __getitem__(self, idx):
        base_idx = idx

        window = self.base_dataset[base_idx]
        signal = window.x
        label  = window.y
        pid    = window.p

        signal, label = self._to_tensors(signal, label)



        transform_names = list(self.transform_fns.keys())
        transformed_signals = []
        for view in range(self.rotation_view):
            selected_transforms = torch.randperm(len(self.transform_fns))[0].tolist()
            transform_name      = transform_names[selected_transforms]
            transform_fn        = self.transform_fns[transform_name]
            transformed_signal  = transform_fn(signal.clone())
            transformed_signals.append(transformed_signal)

        return transformed_signals, label, pid

