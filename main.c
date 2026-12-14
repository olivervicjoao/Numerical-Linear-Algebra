#include "include/vector.h"
#include <stdio.h>

int main(int argc, char **argv)
{
    real x[] = { -3, -4, -1 };
    real y[] = { -3, -4, -1 };

    printf("Vetor x (vetor original): ");
    vector_print(3, x);
    printf("Vetor y (vetor original): ");
    vector_print(3, y);
    printf("Vetor y: ");
    vector_axpy(3, x, y, 0.23124543);
    vector_print(3, y);

    return 0;
}
