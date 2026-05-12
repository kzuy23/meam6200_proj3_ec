import numpy as np

try:
    from .occupancy_map import OccupancyMap
    from .graph_search import graph_search
except ImportError:
    from occupancy_map import OccupancyMap
    from graph_search import graph_search


class WorldTraj(object):

    def __init__(self, world, start, goal):
        """
        This is the constructor for the trajectory object. A fresh trajectory
        object will be constructed before each mission. For a world trajectory,
        the input arguments are start and end positions and a world object.

        Parameters:
            world, World object representing the environment obstacles
            start, xyz position in meters, shape=(3,)
            goal,  xyz position in meters, shape=(3,)
        """

        # planning parameters
        self.resolution = np.array([0.2, 0.2, 0.2])
        self.margin     = 0.4
        self.T_min      = 0.4

        self.world = world

        start = np.asarray(start, dtype=float).ravel()
        goal  = np.asarray(goal,  dtype=float).ravel()

        # graph search
        self.path, _ = graph_search(
            world, self.resolution, self.margin, start, goal, astar=True
        )

        # build occupancy map
        self.occ_map = OccupancyMap(world, self.resolution, self.margin)

        # sparse waypoints
        self.points = self._make_sparse_waypoints(self.path)

        # build trajectory timing and coefficients
        self._build_trajectory(self.points)

    # collision free check
    def _line_is_free(self, p0, p1):
        dist = np.linalg.norm(p1 - p0)
        step = np.min(self.resolution)

        if dist < step:
            return True

        n_check = int(np.ceil(dist / step)) - 1

        for k in range(n_check):
            p = p0 + (p1 - p0) / n_check * (k + 1)
            if self.occ_map.is_occupied_metric(p):
                return False

        return True

    def _make_sparse_waypoints(self, path):
        """
        Build sparse waypoints from the dense graph-search path.
        Consecutive points are skipped whenever the straight-line shortcut
        remains collision-free.
        """
        sparse_pts = [path[0]]

        anchor = path[0]
        idx = 1

        while idx < len(path):
            if self._line_is_free(anchor, path[idx]):
                idx += 1
            else:
                sparse_pts.append(path[idx - 1])
                anchor = path[idx - 1]

        sparse_pts.append(path[-1])
        return np.array(sparse_pts)

    # polynomial row
    def _poly_row(self, tau, deriv):
        """
        Return one row for evaluating a quintic polynomial or one of its
        derivatives at local time tau.
        """
        row = np.zeros(6, dtype=float)

        for power in range(deriv, 6):
            scale = 1.0

            for order in range(deriv):
                scale *= power - order

            row[power] = scale * tau ** (power - deriv)

        return row

    # solve coefficients for one axis
    def _solve_axis_coeffs(self, durations, coords):
        """
        Solve one global linear system for quintic coefficients along one axis.
        """
        durations = np.asarray(durations, dtype=float)
        coords    = np.asarray(coords, dtype=float)

        n_seg = coords.shape[0] - 1
        A = np.zeros((6 * n_seg, 6 * n_seg), dtype=float)
        b = np.zeros(6 * n_seg, dtype=float)

        row_id = 0

        # position constraints
        for seg_id in range(n_seg):
            start_col = 6 * seg_id
            end_col   = 6 * (seg_id + 1)

            A[row_id, start_col:end_col] = self._poly_row(0.0, 0)
            b[row_id] = coords[seg_id]
            row_id += 1

            T = durations[seg_id]

            A[row_id, start_col:end_col] = self._poly_row(T, 0)
            b[row_id] = coords[seg_id + 1]
            row_id += 1

        # velocity and acceleration continuity
        for seg_id in range(n_seg - 1):
            for deriv in (1, 2):
                left_col  = 6 * seg_id
                mid_col   = 6 * (seg_id + 1)
                right_col = 6 * (seg_id + 2)

                A[row_id, left_col:mid_col] = self._poly_row(durations[seg_id], deriv)
                A[row_id, mid_col:right_col] = -self._poly_row(0.0, deriv)
                b[row_id] = 0.0
                row_id += 1

        # start velocity and acceleration
        for deriv in (1, 2):
            A[row_id, 0:6] = self._poly_row(0.0, deriv)
            b[row_id] = 0.0
            row_id += 1

        # end velocity and acceleration
        for deriv in (1, 2):
            A[row_id, 6 * (n_seg - 1):6 * n_seg] = self._poly_row(durations[-1], deriv)
            b[row_id] = 0.0
            row_id += 1

        # jerk constraints at interior segment boundaries
        for seg_id in range(n_seg - 1):
            left_col  = 6 * seg_id
            mid_col   = 6 * (seg_id + 1)
            right_col = 6 * (seg_id + 2)

            A[row_id, left_col:mid_col] = self._poly_row(durations[seg_id], 3)
            b[row_id] = 0.0
            row_id += 1

            A[row_id, mid_col:right_col] = -self._poly_row(0.0, 3)
            b[row_id] = 0.0
            row_id += 1

        assert row_id == 6 * n_seg

        coeff_vec = np.linalg.solve(A, b)
        return coeff_vec.reshape(n_seg, 6)

    # build full spline
    def _build_trajectory(self, points):
        """
        Build segment times and solve quintic polynomial coefficients.
        """
        pts = np.asarray(points, dtype=float)

        segment_times = []

        for k in range(len(pts) - 1):
            dist = np.linalg.norm(pts[k + 1] - pts[k])

            if dist >= 3.0:
                speed = 4.6
            elif dist >= 2.0:
                speed = 3.5
            else:
                speed = 2.5

            segment_times.append(np.maximum(dist / speed, self.T_min))

        self.T_seg = np.asarray(segment_times, dtype=float)
        self.n_seg = len(pts) - 1

        self.t_each = np.zeros(self.n_seg, dtype=float)

        for k in range(self.n_seg):
            if k == 0:
                self.t_each[k] = self.T_seg[k]
            else:
                self.t_each[k] = self.t_each[k - 1] + self.T_seg[k]

        self.t_final = float(self.t_each[-1])

        self.coeffs = np.zeros((self.n_seg, 3, 6), dtype=float)

        for ax in range(3):
            self.coeffs[:, ax, :] = self._solve_axis_coeffs(
                self.T_seg, pts[:, ax]
            )

    def update(self, t):
        """
        Given the present time, return the desired flat output and derivatives.

        Inputs:
            t, time, s

        Outputs:
            flat_output, dict with keys:
                x,        position, m
                x_dot,    velocity, m/s
                x_ddot,   acceleration, m/s**2
                x_dddot,  jerk, m/s**3
                x_ddddot, snap, m/s**4
                yaw,      yaw angle, rad
                yaw_dot,  yaw rate, rad/s
        """

        x        = np.zeros(3)
        x_dot    = np.zeros(3)
        x_ddot   = np.zeros(3)
        x_dddot  = np.zeros(3)
        x_ddddot = np.zeros(3)

        # hold final position after trajectory finishes
        if t >= self.t_final:
            flat_output = {
                'x':        self.points[-1],
                'x_dot':    x_dot,
                'x_ddot':   x_ddot,
                'x_dddot':  x_dddot,
                'x_ddddot': x_ddddot,
                'yaw':      0.0,
                'yaw_dot':  0.0,
            }
            return flat_output

        # find active segment
        seg_id = 0
        tau = t

        for k in range(self.n_seg):
            if t <= self.t_each[k]:
                seg_id = k

                if k == 0:
                    tau = t
                else:
                    tau = t - self.t_each[k - 1]

                break

        # evaluate polynomial for each axis
        for ax in range(3):
            c = self.coeffs[seg_id, ax, :]

            x[ax]        = self._poly_row(tau, 0) @ c
            x_dot[ax]    = self._poly_row(tau, 1) @ c
            x_ddot[ax]   = self._poly_row(tau, 2) @ c
            x_dddot[ax]  = self._poly_row(tau, 3) @ c
            x_ddddot[ax] = self._poly_row(tau, 4) @ c

        flat_output = {
            'x':        x,
            'x_dot':    x_dot,
            'x_ddot':   x_ddot,
            'x_dddot':  x_dddot,
            'x_ddddot': x_ddddot,
            'yaw':      0.0,
            'yaw_dot':  0.0,
        }

        return flat_output