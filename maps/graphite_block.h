#include <vector>

#ifndef POINT_H
#define POINT_H
struct Point {
  double X;
  double Y;
  double Z;
  double alpha_rad;
  double beta_rad;
  double gamma_rad;
  double alpha_deg;
  double beta_deg;
  double gamma_deg;
};
struct Bloc{
  Point points[8];
};

#endif

std::vector<Bloc> ideal_graphite_bloc()
{
    
    /*
    Help to define volumes using Sebastien Procureur's FastMuSim
    .                                                            .
    .                                      P7______________P3    .
    .                                     /                /|    .
    .                                    / |              / |    .
    .                                   /                /  |    .
    .                                  /   |            /   |    .
    .                                P6______________P2     |    .
    .                                |     |          |     |    .
    .    Z                           |                |     |    .
    .    ^                           |    P5 - - - - -| - -P1    .
    .    |     Y                     |   /            |    /     .
    .    |    /                      |                |   /      .
    .    |   /                       | /              |  /       .
    .    |  /                        |                | /        .
    .    |---------> X              P4_______________P0          .
    .                                                            .
    .                                                            .
    */
    Bloc GraphiteCube;
    Bloc GraphiteHat;

    GraphiteCube.points[0].X = +5.57500;           GraphiteCube.points[0].Y = -4.76400;           GraphiteCube.points[0].Z = 13.6000;
    GraphiteCube.points[1].X = GraphiteCube.points[0].X;  GraphiteCube.points[1].Y = +4.76400;           GraphiteCube.points[1].Z = GraphiteCube.points[0].Z;
    GraphiteCube.points[2].X = GraphiteCube.points[0].X;  GraphiteCube.points[2].Y = GraphiteCube.points[0].Y;  GraphiteCube.points[2].Z = 20.1545;
    GraphiteCube.points[3].X = GraphiteCube.points[0].X;  GraphiteCube.points[3].Y = GraphiteCube.points[1].Y;  GraphiteCube.points[3].Z = GraphiteCube.points[2].Z;
    GraphiteCube.points[4].X = -3.47500;           GraphiteCube.points[4].Y = GraphiteCube.points[0].Y;  GraphiteCube.points[4].Z = GraphiteCube.points[0].Z;
    GraphiteCube.points[5].X = GraphiteCube.points[4].X;  GraphiteCube.points[5].Y = GraphiteCube.points[1].Y;  GraphiteCube.points[5].Z = GraphiteCube.points[0].Z;
    GraphiteCube.points[6].X = GraphiteCube.points[4].X;  GraphiteCube.points[6].Y = GraphiteCube.points[0].Y;  GraphiteCube.points[6].Z = GraphiteCube.points[2].Z;
    GraphiteCube.points[7].X = GraphiteCube.points[4].X;  GraphiteCube.points[7].Y = GraphiteCube.points[1].Y;  GraphiteCube.points[7].Z = GraphiteCube.points[2].Z;

    GraphiteHat.points[0].X = GraphiteCube.points[2].X;   GraphiteHat.points[0].Y = GraphiteCube.points[2].Y;   GraphiteHat.points[0].Z = GraphiteCube.points[2].Z;
    GraphiteHat.points[1].X = GraphiteCube.points[3].X;   GraphiteHat.points[1].Y = GraphiteCube.points[3].Y;   GraphiteHat.points[1].Z = GraphiteCube.points[3].Z;
    GraphiteHat.points[2].X = GraphiteHat.points[0].X;    GraphiteHat.points[2].Y = -1.91850;            GraphiteHat.points[2].Z = 23.0000;
    GraphiteHat.points[3].X = GraphiteHat.points[0].X;    GraphiteHat.points[3].Y = +1.91850;            GraphiteHat.points[3].Z = GraphiteHat.points[2].Z;
    GraphiteHat.points[4].X = GraphiteCube.points[6].X;   GraphiteHat.points[4].Y = GraphiteCube.points[6].Y;   GraphiteHat.points[4].Z = GraphiteCube.points[6].Z;
    GraphiteHat.points[5].X = GraphiteCube.points[7].X;   GraphiteHat.points[5].Y = GraphiteCube.points[7].Y;   GraphiteHat.points[5].Z = GraphiteCube.points[7].Z;
    GraphiteHat.points[6].X = GraphiteHat.points[4].X;    GraphiteHat.points[6].Y = GraphiteHat.points[2].Y;    GraphiteHat.points[6].Z = GraphiteHat.points[2].Z;
    GraphiteHat.points[7].X = GraphiteHat.points[4].X;    GraphiteHat.points[7].Y = GraphiteHat.points[3].Y;    GraphiteHat.points[7].Z = GraphiteHat.points[2].Z;

    std::vector<Bloc> geometry;
    geometry.push_back(GraphiteCube);
    geometry.push_back(GraphiteHat);

    return geometry;
}