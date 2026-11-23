"""Wrap NVIDIA SimReady / Isaac props into local physics-ready USDs for the G1 replay scene.
Geometry stays referenced from NVIDIA servers; wrappers add scale, rigid body, colliders, mass and a colour override."""
import sys
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Sdf, Gf, PhysxSchema

B = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/mnt/ntfsdata/vda_humanoid/assets"
S = 0.663  # human -> G1 scale (matches make_robot_traj.py)

def build(name, url, scale, rot_z=0.0, color=None, rigid=False, mass=None, approx="convexHull"):
    path = f"{OUT}/{name}.usda"
    st = Usd.Stage.CreateNew(path); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/Root"); st.SetDefaultPrim(root.GetPrim())
    geom = UsdGeom.Xform.Define(st, "/Root/geom")
    geom.AddRotateZOp().Set(rot_z); geom.AddScaleOp().Set(Gf.Vec3f(*scale))
    geom.GetPrim().GetReferences().AddReference(url)
    # make instanced sub-trees editable so we can add colliders
    for p in Usd.PrimRange(geom.GetPrim()):
        if p.IsInstance(): p.SetInstanceable(False)
    meshes = [p for p in Usd.PrimRange(geom.GetPrim()) if p.IsA(UsdGeom.Mesh)]
    for m in meshes:
        UsdPhysics.CollisionAPI.Apply(m); UsdPhysics.MeshCollisionAPI.Apply(m).CreateApproximationAttr(approx)
    if rigid:
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(mass)
    if color is not None:
        mat = UsdShade.Material.Define(st, "/Root/Looks/Override")
        sh = UsdShade.Shader.Define(st, "/Root/Looks/Override/Shader"); sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        for m in meshes:
            UsdShade.MaterialBindingAPI.Apply(m).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
    st.GetRootLayer().Save()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    r = cache.ComputeWorldBound(root.GetPrim()).ComputeAlignedRange()
    print(name, "meshes", len(meshes), "size", [round(r.GetMax()[i] - r.GetMin()[i], 3) for i in range(3)],
          "min", [round(r.GetMin()[i], 3) for i in range(3)], flush=True)

# mug: real size, NOT scaled with the arm: the Dex3 hand is roughly human-sized, so a real ~8.5 cm mug keeps the
# hand-to-mug proportions of the source videos.  SM_Mug_B1 body is 6.84 cm across in cm units (handle adds 3.3 cm)
k = 0.085 / 0.0684 * 0.0073913042   # 8.5 cm body, 8.4 cm tall
build("mug", f"{B}/Isaac/5.1/Isaac/Props/Mugs/SM_Mug_B1.usd", (k, k, k), color=None,   # keep the asset finish (black, contrasts with the white G1 hands)
      rigid=True, mass=0.15, approx="convexDecomposition")
# saucer: real ~15 cm red lid -> x0.663 ; plate_small is 29.8 cm across, 2.1 cm tall
k = 0.15 * S / 0.298
build("saucer", f"{B}/simready_content/common_assets/props/plate_small/plate_small.usd", (k, k, 0.5),
      color=(0.85, 0.12, 0.06), rigid=True, mass=0.05, approx="convexHull")   # rigid so it can be posed per episode (spawned kinematic)
# table: oaktablesmall 0.9 x 1.2 x 1.01 m; long side across the robot, top height set at spawn via z-scale
build("table", f"{B}/simready_content/common_assets/props/oaktablesmall/oaktablesmall.usd", (1.0, 1.0, 1.0),
      rot_z=90.0, rigid=False, approx="convexHull")
app.close()
