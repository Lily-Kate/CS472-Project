 
#ifndef GRAVITY_H
#define GRAVITY_H

#include <cmath>
#include <vector>
#include <algorithm>

/*
Core Gravity / PArticle Logic
- Create particles with positions and masses
- Calculate the gravitational effect of particles on each other
- Keeping N between 1000 and 2048 per your emailed solo project instructions.
 */

struct Particle {
    double x, y, z;     // position in 3D space
    double mass;
    // add velocity later if doing movement over time
};

struct Acceleration {
    double x = 0, y = 0, z = 0;
};



// Create particles on a regular 3D grid
// Same starting positions for every implementation so comparisons are fair

inline std::vector<Particle> initializeParticles(int n) {

    std::vector<Particle> stars(n);    

    const int width = 16;
    const int height = 8;
    const double spacing = 0.1;  // distance between neighboring stars

    for (int i = 0; i < n; ++i) {

        // convert the particle's index into 3D grid coordinates
        int x = i % width;
        int y = (i / width) % height;
        int z = i / (width * height);

        // multiply by spacing to get actual positions
        // mass is still 1.0 for every particle
        stars[i] = {
            x * spacing,
            y * spacing,
            z * spacing,
            1.0
        };
    }

    return stars;
}


// Calcu total gravitational acceleration on particle "i"

inline Acceleration gravityOn(int i, const std::vector<Particle>& stars) {

    // PLUMMER SOFTENING - from project description
    // Add a small squared value (epsilon^2) to distance squared
    // to prevent division by zero and extremely large accelerations
    // when two particles are very close together.
    const double softeningSquared = 0.01 * 0.01;

    // running total of acceleration on this particle
    // *local variable* so each thread will have its own (privatization)
    Acceleration total;

    // DIRECT SUMMATION - account for every other particle
    for (int j = 0; j < static_cast<int>(stars.size()); ++j) {

        if (i == j) continue;  // particles don't pull on themselves

        // displacement: difference in position including direction
        double dx = stars[j].x - stars[i].x;
        double dy = stars[j].y - stars[i].y;
        double dz = stars[j].z - stars[i].z;

        // squared distance using Pythagorean theorem in 3D
        // plus our Plummer softening value
        double distanceSquared = dx * dx + dy * dy + dz * dz
                               + softeningSquared;

        double distance = std::sqrt(distanceSquared);


        /*
        NEWTON'S LAW OF GRAVITY (from project description)
   
        Force = G * mi * mj / r^2
        Acceleration = force / mi, so mi cancels out.
        G = 1 
        Divide by distance again to account for direction
        when multiplying by dx, dy, dz below.
        distanceSquared * distance = softened distance cubed.
        */

        double scale = stars[j].mass / (distanceSquared * distance);

        // Add this star's gravitational effect to the running total
        // Negative values pull in the opposite direction.
        total.x += dx * scale;
        total.y += dy * scale;
        total.z += dz * scale;
    }

    return total;
}

// now only calculates the gravitational acceleration on each particle

// not yet accounted for...
// acceleration changes velocity, velocity changes position.
// Calculate all accelerations before updating any positions.


#endif
