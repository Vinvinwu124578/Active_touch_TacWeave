# Third-party assets

This repository does not redistribute the upstream URDF, meshes, or generated robot model. The asset script fetches the upstream material directly into the ignored local `vendor/` directory; the simulator reads it and builds the scene in memory.

- [Tactile Gym, revision e83ac969](https://github.com/ac-93/tactile_gym/tree/e83ac969aac6e19d9106896acd051dc3ca2d411f): standard TacTip models and UR5 with standard TacTip URDF. See the upstream [GPL-3.0 license](https://github.com/ac-93/tactile_gym/blob/e83ac969aac6e19d9106896acd051dc3ca2d411f/LICENSE).
- [UR5 asset notice](https://github.com/ac-93/tactile_gym/blob/e83ac969aac6e19d9106896acd051dc3ca2d411f/tactile_gym/assets/robot_assets/ur5/LICENSE.txt): original work by ROS Industrial, modifications by Virtana, Inc., under Apache 2.0 as documented upstream.

Dependencies are installed separately and retain their own license terms.

ShapeNet meshes are not included. Supply a local dataset you are authorized to use. The converter keeps the published training and test IDs separate and caches processed files under ignored `outputs/`.
