// YZ cross-section (x = 0) of 22 kV EVN pole (Gmsh OpenCASCADE kernel)
SetFactory("OpenCASCADE");

// Air domain: y in [-8, 8], z in [0, 18]
Rectangle(1) = {-8.0, 0.0, 0.0, 16.0, 18.0};

// 3 ACSR-120/19 conductors (r = 0.0076 m)
Disk(2) = {-1.1000, 10.1000, 0.0, 0.00760};
Disk(3) = {0.0000, 10.5000, 0.0, 0.00760};
Disk(4) = {1.1000, 10.1000, 0.0, 0.00760};

// Grounded main steel crossarm
Rectangle(5) = {-1.2000, 9.7625, 0.0, 2.4000, 0.0750};

// Tapered BTLT spun-concrete pole body (grounded)
Point(100) = {-0.1750, 0.0, 0.0};
Point(101) = {0.1750, 0.0, 0.0};
Point(102) = {0.0950, 10.2000, 0.0};
Point(103) = {-0.0950, 10.2000, 0.0};
Line(100) = {100, 101};
Line(101) = {101, 102};
Line(102) = {102, 103};
Line(103) = {103, 100};
Curve Loop(100) = {100, 101, 102, 103};
Plane Surface(6) = {100};

// Subtract conductors from air domain
BooleanDifference{ Surface{1}; Delete; }{ Surface{2, 3, 4, 5, 6}; Delete; }

Physical Surface("Air", 10) = {1};
Physical Curve("PhaseA", 1) = { Curve In BoundingBox{-1.1152, 10.0848, -0.1, -1.0848, 10.1152, 0.1} };
Physical Curve("PhaseB", 2) = { Curve In BoundingBox{-0.0152, 10.4848, -0.1, 0.0152, 10.5152, 0.1} };
Physical Curve("PhaseC", 3) = { Curve In BoundingBox{1.0848, 10.0848, -0.1, 1.1152, 10.1152, 0.1} };
Physical Curve("Ground", 4) = { Curve In BoundingBox{-8.1, -0.05, -0.1, 8.1, 0.05, 0.1} };
Physical Curve("Crossarm", 5) = { Curve In BoundingBox{-1.2500, 9.7125, -0.1, 1.2500, 9.8875, 0.1} };
Physical Curve("Pole", 6) = { Curve In BoundingBox{-0.2250, 0.05, -0.1, 0.2250, 10.2500, 0.1} };

// Mesh refinement near the 3 phase conductors
Field[1] = Distance;
Field[1].CurvesList = {
  Curve In BoundingBox{-1.1152, 10.0848, -0.1, -1.0848, 10.1152, 0.1},
  Curve In BoundingBox{-0.0152, 10.4848, -0.1, 0.0152, 10.5152, 0.1},
  Curve In BoundingBox{1.0848, 10.0848, -0.1, 1.1152, 10.1152, 0.1}
};
Field[2] = Threshold;
Field[2].InField = 1;
Field[2].SizeMin = 0.004;
Field[2].SizeMax = 0.45;
Field[2].DistMin = 0.03;
Field[2].DistMax = 2.50;
Background Field = 2;
Mesh.MshFileVersion = 2.2;
