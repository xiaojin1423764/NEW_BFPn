"""Sphere geometry in a beam-aligned, right-handed Cartesian frame (cm).

Laboratory X follows A -> B. O=(0,0,0), A=(-R,0,0), B=(R,0,0).
The selected great circle is Z=0; rotational symmetry makes this general.
Positive tilt rotates the inward ray towards the A side of the radial ray.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SphereGeometry:
    radius: float = 20.0
    source_angle_deg: float = 10.0
    tilt_deg: float = 0.0

    def __post_init__(self):
        if not np.all(np.isfinite([self.radius, self.source_angle_deg, self.tilt_deg])):
            raise ValueError("sphere parameters must be finite")
        if self.radius <= 0 or abs(self.tilt_deg) >= 90:
            raise ValueError("positive radius and an inward ray (|tilt| < 90 degrees) required")

    @property
    def source(self):
        a = np.deg2rad(self.source_angle_deg)
        return self.radius * np.array([-np.cos(a), np.sin(a), 0.0])

    @property
    def rotation(self):
        a = np.deg2rad(self.source_angle_deg + self.tilt_deg)
        # Columns are e_s, e_y, e_z. det=+1, so volume Jacobian is exactly 1.
        return np.array([[np.cos(a), np.sin(a), 0.0],
                         [-np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])

    @property
    def direction(self):
        return self.rotation[:, 0]

    @property
    def center_local(self):
        return -self.source @ self.rotation

    @property
    def march_length(self):
        # Furthest sphere plane in the forward hemisphere of the beam frame.
        return float(self.center_local[0] + self.radius)

    @property
    def chord_length(self):
        return float(2.0 * self.radius * np.cos(np.deg2rad(self.tilt_deg)))

    def to_world(self, local):
        return np.asarray(local) @ self.rotation.T + self.source

    def to_local(self, world):
        return (np.asarray(world) - self.source) @ self.rotation

    def direction_to_world(self, slopes):
        """Map projected slopes (..., u, v) to unit laboratory directions."""
        slopes=np.asarray(slopes, dtype=float)
        if slopes.shape[-1]!=2 or not np.all(np.isfinite(slopes)):
            raise ValueError("finite (u,v) direction slopes required")
        local=np.concatenate((np.ones(slopes.shape[:-1]+(1,)),slopes),axis=-1)
        local/=np.linalg.norm(local,axis=-1,keepdims=True)
        return local@self.rotation.T

    def direction_to_slopes(self, world):
        """Inverse angular map on the forward hemisphere about e_s."""
        local=np.asarray(world, dtype=float)@self.rotation
        if not np.all(np.isfinite(local)) or np.any(local[...,0]<=0):
            raise ValueError("direction must lie in the forward beam hemisphere")
        return local[...,1:]/local[...,:1]

    def ab_depth(self, local):
        return self.to_world(local)[..., 0] + self.radius

    def contains(self, local):
        world = self.to_world(local)
        return np.sum(world * world, axis=-1) <= self.radius**2 * (1 + 1e-13)

    def ray_interval(self, origin, direction):
        """Line/sphere intersection parameters; NaNs denote a missed sphere."""
        origin, direction = np.asarray(origin), np.asarray(direction)
        a = np.sum(direction * direction, axis=-1)
        if np.any(a <= 0) or not np.all(np.isfinite(direction)):
            raise ValueError("ray direction must be finite and nonzero")
        b = np.sum(origin * direction, axis=-1)
        c = np.sum(origin * origin, axis=-1) - self.radius**2
        discriminant = b * b - a * c
        root = np.sqrt(np.maximum(discriminant, 0))
        return (np.where(discriminant >= 0, (-b-root)/a, np.nan),
                np.where(discriminant >= 0, (-b+root)/a, np.nan))

    def metadata(self):
        return dict(radius_cm=self.radius, source_angle_deg=self.source_angle_deg,
                    tilt_deg=self.tilt_deg, O=[0, 0, 0],
                    A=[-self.radius, 0, 0], B=[self.radius, 0, 0],
                    C=self.source.tolist(), direction=self.direction.tolist(),
                    rotation_columns=self.rotation.tolist(),
                    center_local=self.center_local.tolist(),
                    chord_cm=self.chord_length, march_length_cm=self.march_length,
                    exit_point=self.to_world([self.chord_length, 0, 0]).tolist(),
                    depth_definition="X + R, along A -> B; beam distance s is separate",
                    length_unit="cm", jacobian=1.0,
                    angular_map="Omega=(e_s+u*e_y+v*e_z)/sqrt(1+u*u+v*v)")
