from dataclasses import dataclass
import numpy as np
from typing import Dict, Any
import torch
import torch.nn.functional as F
import math
from collections import Counter




# Quaternion Utilities
# =============================================================================








class QuaternionHelpers():

    def __init__(self):
        pass
    

    def generate_random_rotation_matrices(self, batch_size: int, max_angle_deg: float = 90.0, device: str = 'cpu') -> torch.Tensor:
        """Random axis-angle rotations, limited by |angle|<=max_angle_deg."""
        axes = torch.randn(batch_size, 3, device=device)
        axes = F.normalize(axes, p=2, dim=1)
        angles = (torch.rand(batch_size, device=device) * 2 - 1) * max_angle_deg * math.pi / 180.0
        cos_a = torch.cos(angles)
        sin_a = torch.sin(angles)
        K = torch.zeros(batch_size, 3, 3, device=device)
        K[:, 0, 1] = -axes[:, 2]; K[:, 0, 2] = axes[:, 1]
        K[:, 1, 0] = axes[:, 2];  K[:, 1, 2] = -axes[:, 0]
        K[:, 2, 0] = -axes[:, 1]; K[:, 2, 1] = axes[:, 0]
        I = torch.eye(3, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
        K2 = torch.matmul(K, K)
        R = I + sin_a.view(-1, 1, 1) * K + (1 - cos_a).view(-1, 1, 1) * K2
        return R
    
    def apply_rotation_to_signal(self,signal: torch.Tensor, rotation_matrix: torch.Tensor) -> torch.Tensor:
        """
        Apply rotation to 3-axis signals.
        signal: (B, T, C) where C in {3,6}. First 3 acc, last 3 gyro.
        rotation_matrix: (B, 3, 3)
        """
        B, T, C = signal.shape
        if C == 3:
            sig = signal.view(B, T, 3, 1)
            rotated = torch.matmul(rotation_matrix.unsqueeze(0), sig)
            return rotated.squeeze(-1)
        elif C == 6:
            acc = signal[:, :, :3]
            gyr = signal[:, :, 3:6]
            acc_r = self.apply_rotation_to_signal(acc, rotation_matrix)
            gyr_r = self.apply_rotation_to_signal(gyr, rotation_matrix)
            return torch.cat([acc_r, gyr_r], dim=-1)
        else:
            raise ValueError(f"Unsupported channels: {C}")
        
    def apply_rotation_to_signal_1(self,signal: torch.Tensor, rotation_matrix: torch.Tensor) -> torch.Tensor:
        """
        Apply rotation to 3-axis signals.
        signal: (B, T, C) where C in {3,6}. First 3 acc, last 3 gyro.
        rotation_matrix: (B, 3, 3)
        """
        B, T, C = signal.shape
        if C == 3:
            sig = signal.view(B, T, 3, 1)
            rotated = torch.matmul(rotation_matrix.unsqueeze(1), sig)
            return rotated.squeeze(-1)
        elif C == 6:
            acc = signal[:, :, :3]
            gyr = signal[:, :, 3:6]
            acc_r = self.apply_rotation_to_signal_1(acc, rotation_matrix)
            gyr_r = self.apply_rotation_to_signal_1(gyr, rotation_matrix)
            return torch.cat([acc_r, gyr_r], dim=-1)
        else:
            raise ValueError(f"Unsupported channels: {C}")
    
    def apply_rotation_to_sub_signal(self,signal: torch.Tensor, rotation_matrix: torch.Tensor) -> torch.Tensor:
        """
        Apply rotation to 3-axis signals.
        signal: (B, NW, T, C) where C in {3,6}. First 3 acc, last 3 gyro.
        rotation_matrix: (B, 3, 3)
        """
        B, NW,T, C = signal.shape
        if C == 3:
            sig = signal.unsqueeze(-1)
            rotated = torch.matmul(rotation_matrix.unsqueeze(0).unsqueeze(2), sig)
            return rotated.squeeze(-1)
        elif C == 6:
            acc = signal[..., :3]
            gyr = signal[..., 3:6]
            acc_r = self.apply_rotation_to_sub_signal(acc, rotation_matrix)
            gyr_r = self.apply_rotation_to_sub_signal(gyr, rotation_matrix)
            return torch.cat([acc_r, gyr_r], dim=-1)
        else:
            raise ValueError(f"Unsupported channels: {C}")

    def rotation_matrix_to_quaternion(self, R: torch.Tensor) -> torch.Tensor:
        """
        Convert rotation matrix to quaternion (w, x, y, z format).
        Args:
            R: Rotation matrix of shape (..., 3, 3)
        Returns:
            Quaternion of shape (..., 4) in (w, x, y, z) format
        """
        batch_shape = R.shape[:-2]
        R = R.view(-1, 3, 3)
        batch_size = R.shape[0]

        # Normalize determinant sign
        R = R / torch.det(R).unsqueeze(-1).unsqueeze(-1).sign()

        q = torch.zeros(batch_size, 4, device=R.device, dtype=R.dtype)
        trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]

        mask1 = trace > 0
        if mask1.any():
            s = torch.sqrt(trace[mask1] + 1.0) * 2
            q[mask1, 0] = 0.25 * s
            q[mask1, 1] = (R[mask1, 2, 1] - R[mask1, 1, 2]) / s
            q[mask1, 2] = (R[mask1, 0, 2] - R[mask1, 2, 0]) / s
            q[mask1, 3] = (R[mask1, 1, 0] - R[mask1, 0, 1]) / s

        mask2 = (~mask1) & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
        if mask2.any():
            s = torch.sqrt(1.0 + R[mask2, 0, 0] - R[mask2, 1, 1] - R[mask2, 2, 2]) * 2
            q[mask2, 0] = (R[mask2, 2, 1] - R[mask2, 1, 2]) / s
            q[mask2, 1] = 0.25 * s
            q[mask2, 2] = (R[mask2, 0, 1] + R[mask2, 1, 0]) / s
            q[mask2, 3] = (R[mask2, 0, 2] + R[mask2, 2, 0]) / s

        mask3 = (~mask1) & (~mask2) & (R[:, 1, 1] > R[:, 2, 2])
        if mask3.any():
            s = torch.sqrt(1.0 + R[mask3, 1, 1] - R[mask3, 0, 0] - R[mask3, 2, 2]) * 2
            q[mask3, 0] = (R[mask3, 0, 2] - R[mask3, 2, 0]) / s
            q[mask3, 1] = (R[mask3, 0, 1] + R[mask3, 1, 0]) / s
            q[mask3, 2] = 0.25 * s
            q[mask3, 3] = (R[mask3, 1, 2] + R[mask3, 2, 1]) / s

        mask4 = (~mask1) & (~mask2) & (~mask3)
        if mask4.any():
            s = torch.sqrt(1.0 + R[mask4, 2, 2] - R[mask4, 0, 0] - R[mask4, 1, 1]) * 2
            q[mask4, 0] = (R[mask4, 1, 0] - R[mask4, 0, 1]) / s
            q[mask4, 1] = (R[mask4, 0, 2] + R[mask4, 2, 0]) / s
            q[mask4, 2] = (R[mask4, 1, 2] + R[mask4, 2, 1]) / s
            q[mask4, 3] = 0.25 * s

        q = F.normalize(q, p=2, dim=1)
        return q.view(*batch_shape, 4)


    def quaternion_to_rotation_matrix(self,q: torch.Tensor) -> torch.Tensor:
        """Convert quaternion (w,x,y,z) to rotation matrix (...,3,3)."""
        batch_shape = q.shape[:-1]
        q = q.view(-1, 4)
        q = F.normalize(q, p=2, dim=1)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        R = torch.zeros(q.shape[0], 3, 3, device=q.device, dtype=q.dtype)
        R[:, 0, 0] = 1 - 2 * (y**2 + z**2)
        R[:, 0, 1] = 2 * (x*y - z*w)
        R[:, 0, 2] = 2 * (x*z + y*w)
        R[:, 1, 0] = 2 * (x*y + z*w)
        R[:, 1, 1] = 1 - 2 * (x**2 + z**2)
        R[:, 1, 2] = 2 * (y*z - x*w)
        R[:, 2, 0] = 2 * (x*z - y*w)
        R[:, 2, 1] = 2 * (y*z + x*w)
        R[:, 2, 2] = 1 - 2 * (x**2 + y**2)
        return R.view(*batch_shape, 3, 3)


    def quaternion_multiply(self, q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
        """Multiply two quaternions (w,x,y,z)."""
        w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
        w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
        w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2
        return torch.stack([w, x, y, z], dim=-1)


    def quaternion_conjugate(self, q: torch.Tensor) -> torch.Tensor:
        """Conjugate of quaternion (inverse if unit)."""
        q_conj = q.clone()
        q_conj[..., 1:] *= -1
        return q_conj





@dataclass
class Window:
    x: np.ndarray      # shape [C, T]
    y: int             # label
    p: int             # participant id
    dataset: str
    meta: Dict[str, Any] = None  # optional: start_idx, end_idx, etc.


class DatasetWrapper:
    def __init__(self, dataset):
        """
        dataset: an object like PAMAP2, with:
          - name
          - training_final / validation_final / testing_final
          - training_cleaned / validation_cleaned / test_cleaned
          - idx: dict mapping sensor names to [i, j, k]
        """
        self.dataset = dataset

    def get_windows(self, split="train"):
        """
        Returns a list[Window] with x:[C,T], y:int, subject:int, dataset:str
        """
        if split == "train":
            data = self.dataset.training_final
        elif split == "val":
            data = self.dataset.validation_final
        elif split == "test":
            data = self.dataset.testing_final
        else:
            raise ValueError(f"Unknown split: {split}")

        windows = []
        for x, y, subj in data:
            # x is already [C, T] in your prepare_dataset
            windows.append(Window(
                x=x,
                y=y,
                p=subj,
                dataset=self.dataset.name,
                meta=None
            ))
        return windows

    def get_sequences(self, split="train"):
        """
        Returns a dict[subject_id] -> DataFrame with full continuous sequences,
        AFTER preprocessing / cleaning / normalization (whatever you consider canonical).
        Useful for scenarios with drift over time.
        """
        if split == "train":
            # choose whether you want cleaned or normalized; for now cleaned:
            return self.dataset.training_cleaned
        elif split == "val":
            return self.dataset.validation_cleaned
        elif split == "test":
            return self.dataset.test_cleaned
        else:
            raise ValueError(f"Unknown split: {split}")

    def get_sensor_indices(self, sensor_name: str):
        """
        Returns the [i, j, k] indices for a given sensor triplet name
        (e.g. 'ankle_acc16g').
        """
        print(self.dataset)
        return self.dataset.get_sensor_indices(sensor_name)



class OrientationScenarios:
    def __init__(self, wrapper: DatasetWrapper, sensor_name: str):
        self.wrapper = wrapper
        self.sensor_idx = wrapper.get_sensor_indices(sensor_name)
        self.label_index = wrapper.dataset.get_label_index()


    def segment_sequences(self, sequence, window_size, overlapping):
        """
        Segments the full sequences into windows of given size and overlap.
        Returns a dict[subject_id] -> list of Window objects.
        """
        segments = []

        for participant_id, tuple in sequence.items():

            num_rows = tuple[0].shape[1]
            df = tuple[0]
            labels = tuple[1]
            start = 0

            print(df.shape)
            while start < num_rows:
                end = start + window_size
                if end > num_rows:
                    break

                segment = df[:, start:end].clone()  # Make a copy to avoid modifying the original
                # print(segment.shape)
                # Calculate the majority label in this segment
                label_counts = Counter(labels[start:end])
                majority_label = label_counts.most_common(1)[0][0]
                
                segments.append(Window(
                    x=segment,
                    y=self.wrapper.dataset.mapping[int(majority_label.item())],
                    p=participant_id,
                    dataset=self.wrapper.dataset.name,
                    meta={'start_idx': start, 'end_idx': end}
                ))
                start += overlapping
        return segments
    
    def original_dataset_from_sequence(self, split):
        base_sequences = self.wrapper.get_sequences(split)
        rotated = {}
        for p, w in base_sequences.items():
            x_new = torch.from_numpy(w.to_numpy()[:,self.sensor_idx].T.copy())  # shape [C, T]
            x_label = torch.from_numpy(w.to_numpy()[:,self.label_index].T.copy())  # shape [1, T]

            rotated[p] = (x_new, x_label)
        
        final_segmented_data = self.segment_sequences(rotated, window_size=128, overlapping=64)
        return final_segmented_data

    def original_dataset(self, split):
        base_windows = self.wrapper.get_windows(split)
        rotated = []
        rotation_helper = QuaternionHelpers()
        for w in base_windows:
            x_new = w.x[self.sensor_idx].copy()
            rotated.append(Window(
                x=x_new,
                y=w.y,
                p=w.p,
                dataset=w.dataset,
                meta=w.meta
            ))
        return rotated
    def constant_per_window_rotation(self, split, probabability=1.0, max_angle_deg=180):
        base_windows = self.wrapper.get_windows(split)
        rotated = []
        rotation_helper = QuaternionHelpers()
        for w in base_windows:
            x_new = w.x[self.sensor_idx]
            vecs = x_new.copy()      # [3, T]
            if np.random.rand() < probabability:
                R = rotation_helper.generate_random_rotation_matrices(batch_size = 1, max_angle_deg = max_angle_deg).cpu()
            else:
                R = np.eye(3)
            x_new = rotation_helper.apply_rotation_to_signal(
                signal = torch.tensor(vecs.T,dtype=torch.float32).unsqueeze(0),   # [1, T, 3]
                rotation_matrix = torch.tensor(R,dtype=torch.float32)              # [1, 3, 3]
            ).squeeze(0).T   # back to [3, T]
            rotated.append(Window(
                x=x_new,
                y=w.y,
                p=w.p,
                dataset=w.dataset,
                meta=w.meta
            ))
        return rotated
    
    def constant_per_sequence_rotation(self, split, probabability=1.0, max_angle_deg=180):
        base_sequences = self.wrapper.get_sequences(split)
        rotated_sequences = {}
        rotation_helper = QuaternionHelpers()
        for subject_id, seq in base_sequences.items():
            x_new = seq.to_numpy()[:,self.sensor_idx].copy()   # shape [T, C]
            if np.random.rand() < probabability:
                R = rotation_helper.generate_random_rotation_matrices(batch_size = 1, max_angle_deg = max_angle_deg).cpu()
            else:
                R = np.eye(3)
            x_new = x_new.T # [C, T]
            vecs = x_new.copy()  # [3, T]
            x_new = rotation_helper.apply_rotation_to_signal(
                signal = torch.tensor(vecs.T,dtype=torch.float32).unsqueeze(0),   # [1, T, 3]
                rotation_matrix = torch.tensor(R,dtype=torch.float32)              # [1, 3, 3]
            ).squeeze(0).T   # back to [3, T]# apply rotation
            rotated_sequences[subject_id] = x_new
        return rotated_sequences





    def piecewise_non_smooth_per_window_rotation(self, split: str, tao: int = 8, probability: float = 0.5, max_angle_deg: int = 180):
        """
        Applies a piecewise, non-smooth rotation to windows of data within a split.
        This method divides the input data into windows and applies random rotations to each window.
        The rotation is non-smooth, meaning each window can have a distinct rotation angle, potentially causing abrupt changes between windows.
        Args:
            split (str): Specifies which data split to apply the rotation to (e.g., 'train', 'test').
                Used to select the subset of data for augmentation.
            tao (int, optional): The size of each window (number of samples per window).
                Determines how many samples are grouped together for each rotation. Default is 8.
            probability (float, optional): The probability of applying a rotation to a given window.
                Controls the likelihood that a window will be rotated. Default is 0.5.
            max_angle_deg (int, optional): The maximum rotation angle in degrees.
                The rotation angle for each window is randomly chosen between 0 and this value. Default is 180.
        Returns:
            rotated (list of Window): A list of Window objects with the applied piecewise non-smooth rotations.
        """
        base_windows = self.wrapper.get_windows(split)
        rotated = []
        rotation_helper = QuaternionHelpers()
        for w in base_windows:
            x_new = w.x[self.sensor_idx].copy()
            vecs = x_new.T     # [T, 6]
            T = vecs.shape[0]
            num_windows = T // tao

            if T % tao != 0:
                num_windows += 1  # account for last partial window

            vecs = vecs.reshape(1, num_windows, tao, 6)
            print(vecs.shape)
            if np.random.rand() < probability:
                R = rotation_helper.generate_random_rotation_matrices(batch_size = num_windows, max_angle_deg = max_angle_deg).cpu()
                vecs_rotated = rotation_helper.apply_rotation_to_sub_signal(
                    signal = torch.tensor(vecs,dtype=torch.float32),   # [1, n_windows, tao, 3]
                    rotation_matrix = torch.tensor(R,dtype=torch.float32)              # [n_windows, 3, 3]
                )
                vecs_rotated = vecs_rotated.squeeze(0)  # [n_windows, tao, 6]
                vecs_rotated = vecs_rotated.permute(0, 2, 1)  # [n_windows, 6, tao]
                vecs_rotated = vecs_rotated.reshape(6, num_windows * tao)  # [6, T]
                x_new = vecs_rotated
            rotated.append(Window(
                x=x_new,
                y=w.y,
                p=w.p,
                dataset=w.dataset,
                meta=w.meta
            ))
        return rotated

    def piecewise_non_smooth_per_sequence_rotation(self, split: str, tao: int = 8, probability: float = 0.5, max_angle_deg: int = 180):
        """
        Applies a piecewise, non-smooth rotation to full sequence of data within a split.
        This method divides the input data into windows and applies random rotations to each window.
        The rotation is non-smooth, meaning each window can have a distinct rotation angle, potentially causing abrupt changes between windows.
        Args:
            split (str): Specifies which data split to apply the rotation to (e.g., 'train', 'test').
                Used to select the subset of data for augmentation.
            tao (int, optional): The size of each window (number of samples per window).
                Determines how many samples are grouped together for each rotation. Default is 8.
            probability (float, optional): The probability of applying a rotation to a given window.
                Controls the likelihood that a window will be rotated. Default is 0.5.
            max_angle_deg (int, optional): The maximum rotation angle in degrees.
                The rotation angle for each window is randomly chosen between 0 and this value. Default is 180.
        Returns:
            rotated (list of Window): A list of Window objects with the applied piecewise non-smooth rotations.
        """
        base_sequences = self.wrapper.get_sequences(split)
        rotated = {}
        rotation_helper = QuaternionHelpers()
        for p, w in base_sequences.items():
            x_new = w.to_numpy()[:,self.sensor_idx].T.copy()  # shape [C, T]
            x_label = torch.from_numpy(w.to_numpy()[:,self.label_index].T.copy())  # shape [1, T]
            vecs = x_new.T       # [T, C]
            T, C = vecs.shape
            num_windows = T // tao
            T_trunc = num_windows * tao
            vecs = vecs[:T_trunc, :]  # truncate to fit
            vecs = torch.from_numpy(vecs.reshape(1, num_windows, tao, C)).to(torch.float32)
            device = vecs.device if isinstance(vecs, torch.Tensor) else 'cpu'

            R_all = rotation_helper.generate_random_rotation_matrices(
                batch_size=num_windows,
                max_angle_deg=max_angle_deg,
                device=device
            )  # [n_windows, 3, 3]

            # --- Step 2: sample window-wise decisions ---
            # scalar probability "probability" applied per window
            prob_vec = torch.rand(num_windows, device=device)          # [n_windows]
            mask = (prob_vec < probability)                            # [n_windows] bool

            # --- Step 3: build final R with identity where we don't rotate ---
            I = torch.eye(3, device=device).unsqueeze(0).expand(num_windows, -1, -1)  # [n_windows, 3, 3]
            mask_3x3 = mask.view(num_windows, 1, 1)                                   # [n_windows, 1, 1]

            R_final = torch.where(mask_3x3, R_all, I)  # [n_windows, 3, 3]

            # --- Step 4: apply rotations ---
            vecs_rotated = rotation_helper.apply_rotation_to_sub_signal(
                signal=vecs,            # [1, n_windows, tao, 6]
                rotation_matrix=R_final # [n_windows, 3, 3]
            )

            B, NW, T, C = vecs_rotated.shape  # C = 6

            vecs_rotated_seq = vecs_rotated.squeeze(0).reshape(NW * T, C)  # (T_trunc, 6)
            x_new_rotated = vecs_rotated_seq.T   
            rotated[p] = (x_new_rotated, x_label)
        
        final_segmented_data = self.segment_sequences(rotated, window_size=128, overlapping=64)
        return final_segmented_data
        
    def piecewise_smooth_per_sequence_rotation(
        self,
        split: str,
        tao: int = 8,
        probability: float = 0.5,
        max_step_deg: int = 10,   # <- small step, not 180!
        ):
        """
        Smooth version: orientation drifts gradually along the sequence.
        Instead of independent big rotations per window, we apply small
        incremental rotations that accumulate over windows.
        """
        base_sequences = self.wrapper.get_sequences(split)
        rotated = {}
        rotation_helper = QuaternionHelpers()

        for p, w in base_sequences.items():
            # x_new: [C, T], C should be 6
            x_new = torch.from_numpy(w.to_numpy()[:, self.sensor_idx].T.copy())  # shape [C, T]
            x_label = torch.from_numpy(w.to_numpy()[:,self.label_index].T.copy())  # shape [1, T]
            vecs = x_new.T
            T, C = vecs.shape
            T = vecs.shape[0]
            num_windows = T // tao
            T_trunc = num_windows * tao
            vecs = vecs[:T_trunc, :]  # truncate to fit

            # reshape to [1, n_windows, tao, 6]
            vecs = torch.as_tensor(vecs, dtype=torch.float32)
            device = vecs.device
            vecs = vecs.reshape(1, num_windows, tao, C).to(torch.float32)

            # 1) Sample SMALL step rotations for each window
            R_step = rotation_helper.generate_random_rotation_matrices(
                batch_size=num_windows,
                max_angle_deg=max_step_deg,   # small step per window
                device=device,
            )  # [n_windows, 3, 3]

            # 2) Build smooth rotations by accumulating steps
            R_final = torch.zeros_like(R_step)  # [n_windows, 3, 3]
            R_cur = torch.eye(3, device=device)  # current orientation

            for i in range(num_windows):
                # with some probability, we change orientation a bit
                if torch.rand(1, device=device).item() < probability:
                    # NOTE: left-multiply so R_cur is updated by a small step
                    R_cur = R_step[i] @ R_cur

                # store the current rotation for this window
                R_final[i] = R_cur

            # 3) Apply these per-window rotations
            vecs_rotated = rotation_helper.apply_rotation_to_sub_signal(
                signal=vecs,         # [1, n_windows, tao, 6]
                rotation_matrix=R_final,  # [n_windows, 3, 3]
            )

            B, NW, T, C = vecs_rotated.shape  # C = 6

            vecs_rotated_seq = vecs_rotated.squeeze(0).reshape(NW * T, C)  # (T_trunc, 6)
            x_new_rotated = vecs_rotated_seq.T    
            rotated[p] = (x_new_rotated, x_label)

        final_segmented_data = self.segment_sequences(rotated, window_size=128, overlapping=64)
        return final_segmented_data

