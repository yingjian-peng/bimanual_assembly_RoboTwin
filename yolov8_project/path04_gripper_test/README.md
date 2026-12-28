# DH Gripper Test

This test is for the DH Modbus RTU gripper used by
`dual_arm_force_ws/dual_arm_control/DH_gripper.py`.

It is not the OnRobot protocol and does not use the `onrobot` package.

## Current Connection Settings

- Port: `/dev/ttyUSB0`
- Baudrate: `115200`
- Format: `8-N-1`
- Modbus slave ID: `1`

## Run

From `/home/peng/yolov8_project`:

```bash
conda activate admittance_env
hash -r
export PATH="$CONDA_PREFIX/bin:$PATH"
unset PYTHONPATH
python path04_gripper_test/scripts/test_gripper_rtu.py
```

The program first reads the initialization and gripper-status registers.
It does not move the gripper automatically.

Commands:

- `i`: normal initialization (`0x0100 = 0x01`)
- `o`: open (`0x0104 = 30`, then `0x0103 = 1000`)
- `c`: close (`0x0104 = 30`, `0x0101 = 30`, then `0x0103 = 100`)
- `s`: read status and target-position feedback
- `q`: quit

If Ubuntu reports that `/dev/ttyUSB0` cannot be opened, check that the USB-RS485
adapter is connected and make sure the user has serial access, for example with
`sudo usermod -aG dialout "$USER"` followed by a new login. Do not run two
programs that use the same serial port at the same time.
