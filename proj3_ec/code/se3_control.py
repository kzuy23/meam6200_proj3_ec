import numpy as np
from scipy.spatial.transform import Rotation
# "D:\Download-D\Meam6200-projects\proj1_1\proj1_1\meam620\proj1_1\code\se3_control.py"
class SE3Control(object):
    """

    """
    def __init__(self, quad_params):
        """
        This is the constructor for the SE3Control object. You may instead
        initialize any parameters, control gain values, or private state here.

        For grading purposes the controller is always initialized with one input
        argument: the quadrotor's physical parameters. If you add any additional
        input arguments for testing purposes, you must provide good default
        values!

        Parameters:
            quad_params, dict with keys specified by crazyflie_params.py

        """

        # Quadrotor physical parameters.
        self.mass            = quad_params['mass'] # kg
        self.Ixx             = quad_params['Ixx']  # kg*m^2
        self.Iyy             = quad_params['Iyy']  # kg*m^2
        self.Izz             = quad_params['Izz']  # kg*m^2
        self.arm_length      = quad_params['arm_length'] # meters
        self.rotor_speed_min = quad_params['rotor_speed_min'] # rad/s
        self.rotor_speed_max = quad_params['rotor_speed_max'] # rad/s
        self.k_thrust        = quad_params['k_thrust'] # N/(rad/s)**2
        self.k_drag          = quad_params['k_drag']   # Nm/(rad/s)**2

        # You may define any additional constants you like including control gains.
        self.inertia = np.diag(np.array([self.Ixx, self.Iyy, self.Izz])) # kg*m^2
        self.g = 9.81 # m/s^2

        # STUDENT CODE HERE
        # position gains (outer loop)
        self.Kp = np.diag([8.3, 8.3, 15])
        self.Kd = np.diag([4.5, 4.5, 3])

        # attitude gains (inner loop)
        self.KR     = np.diag([1800, 1800, 20])
        self.Komega = np.diag([100,  100,  15])

    def update(self, t, state, flat_output):
        """
        This function receives the current time, true state, and desired flat
        outputs. It returns the command inputs.

        Inputs:
            t, present time in seconds
            state, a dict describing the present state with keys
                x, position, m
                v, linear velocity, m/s
                q, quaternion [i,j,k,w]
                w, angular velocity, rad/s
            flat_output, a dict describing the present desired flat outputs with keys
                x,        position, m
                x_dot,    velocity, m/s
                x_ddot,   acceleration, m/s**2
                x_dddot,  jerk, m/s**3
                x_ddddot, snap, m/s**4
                yaw,      yaw angle, rad
                yaw_dot,  yaw rate, rad/s

        Outputs:
            control_input, a dict describing the present computed control inputs with keys
                cmd_motor_speeds, rad/s
                cmd_thrust, N (for debugging and laboratory; not used by simulator)
                cmd_moment, N*m (for debugging; not used by simulator)
                cmd_q, quaternion [i,j,k,w] (for laboratory; not used by simulator)
        """
        cmd_motor_speeds = np.zeros((4,))
        cmd_thrust = 0
        cmd_moment = np.zeros((3,))
        cmd_q = np.zeros((4,))

        # STUDENT CODE HERE
        # unpack the current state
        x   = state['x']
        v   = state['v']
        q   = state['q']
        w   = state['w']
        R   = Rotation.from_quat(q).as_matrix()   

        # unpack the desired flat outputs
        x_des   = flat_output['x']
        v_des   = flat_output['x_dot']
        a_des   = flat_output['x_ddot']
        yaw_des = flat_output['yaw']

        # compute the desired acceleration and F_des
        e_x = x - x_des          # position error
        e_v = v - v_des          # velocity error

        r_ddot_des = a_des - self.Kd @ e_v - self.Kp @ e_x

        F_des = self.mass * r_ddot_des + np.array([0, 0, self.mass * self.g])

        # compute thrust
        b3 = R @ np.array([0, 0, 1])          
        cmd_thrust = float(np.dot(b3, F_des))

        # compute the desired rotation matrix
        b3_des = F_des / np.linalg.norm(F_des)

        a_psi = np.array([np.cos(yaw_des), np.sin(yaw_des), 0.0])

        b2_des_raw = np.cross(b3_des, a_psi)
        b2_des = b2_des_raw / np.linalg.norm(b2_des_raw)

        b1_des = np.cross(b2_des, b3_des)

        R_des = np.column_stack([b1_des, b2_des, b3_des])  # (Eq. 38)

        # compute orientation and angular velocity errors
        error_mat = R_des.T @ R - R.T @ R_des
        e_R = 0.5 * np.array([error_mat[2, 1],
                            error_mat[0, 2],
                            error_mat[1, 0]])

        e_w = w  

        # compute moment
        cmd_moment = self.inertia @ (-self.KR @ e_R - self.Komega @ e_w)

        # individual rotor forces and speeds
        k = self.k_drag / self.k_thrust
        L = self.arm_length
        to_TM = np.array([[1,   1,   1,   1],
                        [0,   L,   0,  -L],
                        [-L,  0,   L,   0],
                        [k,  -k,   k,  -k]])

        wrench = np.array([cmd_thrust,
                        cmd_moment[0],
                        cmd_moment[1],
                        cmd_moment[2]])

        F_rotors = np.linalg.solve(to_TM, wrench)
        F_rotors = np.clip(F_rotors, 0, None)         # rotor forces must be non-negative

        cmd_motor_speeds = np.sqrt(F_rotors / self.k_thrust)
        cmd_motor_speeds = np.clip(cmd_motor_speeds,
                                self.rotor_speed_min,
                                self.rotor_speed_max)

        # desired quarternions
        cmd_q = Rotation.from_matrix(R_des).as_quat()  # [i, j, k, w]
        
        control_input = {'cmd_motor_speeds':cmd_motor_speeds,
                         'cmd_thrust':cmd_thrust,
                         'cmd_moment':cmd_moment,
                         'cmd_q':cmd_q}
        return control_input