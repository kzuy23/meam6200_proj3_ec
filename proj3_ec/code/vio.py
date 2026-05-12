#%% Imports
import numpy as np
from numpy.linalg import inv
from numpy.linalg import norm
from scipy.spatial.transform import Rotation

#%% Helper
def skew(v):
    v = v.ravel()
    return np.array([[ 0,    -v[2],  v[1]],
                     [ v[2],  0,    -v[0]],
                     [-v[1],  v[0],  0   ]])


#%% Functions

def nominal_state_update(nominal_state, w_m, a_m, dt):
    """
    function to perform the nominal state update

    :param nominal_state: State tuple (p, v, q, a_b, w_b, g)
                    all elements are 3x1 vectors except for q which is a Rotation object
    :param w_m: 3x1 vector - measured angular velocity in radians per second
    :param a_m: 3x1 vector - measured linear acceleration in meters per second squared
    :param dt: duration of time interval since last update in seconds
    :return: new tuple containing the updated state
    """
    p, v, q, a_b, w_b, g = nominal_state

    R = q.as_matrix()

    # subtract a_bias, rotate to world frame, and add g
    a_corrected = R @ (a_m - a_b) + g

    new_p = p + v * dt + 0.5 * a_corrected * dt**2
    new_v = v + a_corrected * dt

    # small rotation from gyro
    delta_angle = ((w_m - w_b) * dt).ravel()
    new_q = q * Rotation.from_rotvec(delta_angle)

    return new_p, new_v, new_q, a_b, w_b, g


def error_covariance_update(nominal_state, error_state_covariance, w_m, a_m, dt,
                            accelerometer_noise_density, gyroscope_noise_density,
                            accelerometer_random_walk, gyroscope_random_walk):
    """
    Function to update the error state covariance matrix
 
    :param nominal_state: State tuple (p, v, q, a_b, w_b, g)
                        all elements are 3x1 vectors except for q which is a Rotation object
    :param error_state_covariance: 18x18 initial error state covariance matrix
    :param w_m: 3x1 vector - measured angular velocity in radians per second
    :param a_m: 3x1 vector - measured linear acceleration in meters per second squared
    :param dt: duration of time interval since last update in seconds
    :param accelerometer_noise_density: standard deviation of accelerometer noise
    :param gyroscope_noise_density: standard deviation of gyro noise
    :param accelerometer_random_walk: accelerometer random walk rate
    :param gyroscope_random_walk: gyro random walk rate
    :return:
    """
    p, v, q, a_b, w_b, g = nominal_state
 
    R = q.as_matrix()
 
    I3 = np.eye(3)
 
    # a_corrected in the body frame
    a_corrected = (a_m - a_b).ravel()
 
    # matrix of a_corrected
    skew_a = skew(a_corrected)
 
    # rotation matrix corresponding to the small rotation
    delta_angle = ((w_m - w_b) * dt).ravel()
    R_delta_T = Rotation.from_rotvec(delta_angle).as_matrix().T
 
    # 18x18 Jacobian of the error-state dynamics
    Fx = np.zeros((18, 18))
 
    Fx[0:3,   0:3]  = I3
    Fx[0:3,   3:6]  = I3 * dt
 
    Fx[3:6,   3:6]  = I3
    Fx[3:6,   6:9]  = -R @ skew_a * dt
    Fx[3:6,   9:12] = -R * dt
    Fx[3:6,  15:18] = I3 * dt
 
    Fx[6:9,   6:9]  = R_delta_T
    Fx[6:9,  12:15] = -I3 * dt
 
    Fx[9:12,  9:12]  = I3
    Fx[12:15, 12:15] = I3
    Fx[15:18, 15:18] = I3
 
    # Fi (18x12) matrix maps the four noise impulse vectors into the error state
    Fi = np.zeros((18, 12))
    Fi[3:6,   0:3]  = I3
    Fi[6:9,   3:6]  = I3
    Fi[9:12,  6:9]  = I3
    Fi[12:15, 9:12] = I3
 
    # Qi is the 12x12 covariance of the noise impulse vector
    Vi      = (accelerometer_noise_density**2 * dt) * I3
    Theta_i = (gyroscope_noise_density**2    * dt) * I3
    Ai      = (accelerometer_random_walk**2  * dt) * I3
    Omega_i = (gyroscope_random_walk**2      * dt) * I3
 
    Qi = np.zeros((12, 12))
    Qi[0:3,   0:3]  = Vi
    Qi[3:6,   3:6]  = Theta_i
    Qi[6:9,   6:9]  = Ai
    Qi[9:12,  9:12] = Omega_i
 
    P = error_state_covariance
    new_P = Fx @ P @ Fx.T + Fi @ Qi @ Fi.T
 
    return new_P

def measurement_update_step(nominal_state, error_state_covariance, uv, Pw, error_threshold, Q):
    """
    Function to update the nominal state and the error state covariance matrix based on a single
    observed image measurement uv, which is a projection of Pw.

    :param nominal_state: State tuple (p, v, q, a_b, w_b, g)
                        all elements are 3x1 vectors except for q which is a Rotation object
    :param error_state_covariance: 18x18 initial error state covariance matrix
    :param uv: 2x1 vector of image measurements
    :param Pw: 3x1 vector world coordinate
    :param error_threshold: inlier threshold
    :param Q: 2x2 image covariance matrix
    :return: new_state_tuple, new error state covariance matrix
    """
    p, v, q, a_b, w_b, g = nominal_state

    R = q.as_matrix()

    # transform world points into the camera frame
    Pc = R.T @ (Pw - p)
    Xc, Yc, Zc = Pc.ravel()

    # project onto image plane
    uv_pred = np.array([[Xc / Zc],
                        [Yc / Zc]])

    innovation = uv - uv_pred

    # reject measurement
    if norm(innovation) > error_threshold:
        return (p, v, q, a_b, w_b, g), error_state_covariance, innovation

    u_pred = Xc / Zc
    v_pred = Yc / Zc

    # Jacobian of the projection function with respect to Pc
    dz_dPc = (1.0 / Zc) * np.array([[1, 0, -u_pred],
                                      [0, 1, -v_pred]])

    # Jacobian of Pc with respect to the orientation error
    dPc_dtheta = skew(Pc.ravel())

    # Jacobian of Pc with respect to the position error
    dPc_dp = -R.T

    dz_dp     = dz_dPc @ dPc_dp
    dz_dtheta = dz_dPc @ dPc_dtheta

    # Jacobian H (2x18).
    H = np.zeros((2, 18))
    H[:, 0:3] = dz_dp
    H[:, 6:9] = dz_dtheta

    P = error_state_covariance

    # EKF gain
    S = H @ P @ H.T + Q
    K = P @ H.T @ inv(S)

    # error state correction
    delta_x = K @ innovation

    delta_p  = delta_x[0:3]
    delta_v  = delta_x[3:6]
    delta_th = delta_x[6:9]
    delta_ab = delta_x[9:12]
    delta_wb = delta_x[12:15]
    delta_g  = delta_x[15:18]

    # apply corrections to the nominal state 
    new_p   = p   + delta_p
    new_v   = v   + delta_v
    new_q   = q   * Rotation.from_rotvec(delta_th.ravel())
    new_a_b = a_b + delta_ab
    new_w_b = w_b + delta_wb
    new_g   = g   + delta_g

    I18 = np.eye(18)
    IKH = I18 - K @ H
    new_P = IKH @ P @ IKH.T + K @ Q @ K.T

    return (new_p, new_v, new_q, new_a_b, new_w_b, new_g), new_P, innovation