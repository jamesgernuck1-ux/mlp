#include <iostream>
#include <cmath>
#include <iterator>
#include <cstdlib>
#include <random>
#include <algorithm>

using namespace std;

const float e = 2.718281828459045;
const int layer1Count = 32;
const int layer2Count = 32;
const int layer3Count = 10;
const float learningRate = 0.05;
const float errorThresh = 0.05;

extern float images[100][784];
extern int labels[100];

extern float testImages[100][784];
extern int testLabels[100];

float expected[10][10] = {{0.9,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1},{0.1,0.9,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1},{0.1,0.1,0.9,0.1,0.1,0.1,0.1,0.1,0.1,0.1},{0.1,0.1,0.1,0.9,0.1,0.1,0.1,0.1,0.1,0.1},{0.1,0.1,0.1,0.1,0.9,0.1,0.1,0.1,0.1,0.1},{0.1,0.1,0.1,0.1,0.1,0.9,0.1,0.1,0.1,0.1},{0.1,0.1,0.1,0.1,0.1,0.1,0.9,0.1,0.1,0.1},{0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.9,0.1,0.1},{0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.9,0.1},{0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.9}};

float error = 1;

const int inputLength = sizeof(images[0])/sizeof(images[0][0]);

float layer1Weights[layer1Count][inputLength] = {};
float layer2Weights[layer2Count][layer1Count] = {};
float layer3Weights[layer3Count][layer2Count] = {};
float layer1Biases[layer1Count] = {};
float layer2Biases[layer2Count] = {};
float layer3Biases[layer3Count] = {};

float layer3BiasGradients[layer3Count] = {};
float layer2BiasGradients[layer2Count] = {};
float layer1BiasGradients[layer1Count] = {};
float layer3WeightGradients[layer3Count][layer2Count] = {};
float layer2WeightGradients[layer2Count][layer1Count] = {};
float layer1WeightGradients[layer1Count][inputLength] = {};

float layer1Neurons[layer1Count] = {};
float layer2Neurons[layer2Count] = {};
float layer3Neurons[layer3Count] = {};


int setup() {
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<double> unif(-0.1, 0.1);

    for (int i = 0; i < layer1Count; i++) {
        for (int n = 0; n < inputLength; n++) {
            layer1Weights[i][n] = unif(gen);
        }
    }

    for (int i = 0; i < layer2Count; i++) {
        for (int n = 0; n < layer1Count; n++) {
            layer2Weights[i][n] = unif(gen);
        }
    }

    for (int i = 0; i < layer3Count; i++) {
        for (int n = 0; n < layer2Count; n++) {
            layer3Weights[i][n] = unif(gen);
        }
    }

    for (int n = 0; n < layer1Count; n++) { layer1Biases[n] = unif(gen); }
    for (int n = 0; n < layer2Count; n++) { layer2Biases[n] = unif(gen); }
    for (int n = 0; n < layer3Count; n++) { layer3Biases[n] = unif(gen); }

    return 0;
}

std::array<int, 100> generateShuffledNumbers() {
    std::array<int, 100> numbers;

    // Fill the array with 1 to 100
    for (int i = 0; i < 100; ++i) {
        numbers[i] = i;
    }

    // Random number generator
    std::random_device rd;
    std::mt19937 g(rd());

    // Shuffle the array
    std::shuffle(numbers.begin(), numbers.end(), g);

    return numbers;
}


float sig(float x) {
    float a = 1.0/(1.0+exp(-x));
    return a;
}

float z(int len, float weights[], float bias, float inputs[]) {
    float z = 0;
    for (int i = 0; i < len; i++) {
        z += weights[i]*inputs[i];
    }
    z+=bias;
    return z;
}

int main() {
    setup();
    while (error > errorThresh) {
        error = 0;
        std::array<int, 100> shuffledNumbers = generateShuffledNumbers();
        for (int example = 0; example < 100; example++) {
            //Compute layer 1
            for (int i = 0; i < layer1Count; i++) {
                layer1Neurons[i] = sig(z(inputLength, layer1Weights[i], layer1Biases[i], images[shuffledNumbers[example]]));
            }
            //Compute layer 2
            for (int i = 0; i < layer2Count; i++) {
                layer2Neurons[i] = sig(z(layer1Count, layer2Weights[i], layer2Biases[i], layer1Neurons));
            }
            //Compute layer 3
            for (int i = 0; i < layer3Count; i++) {
                layer3Neurons[i] = sig(z(layer2Count, layer3Weights[i], layer3Biases[i], layer2Neurons));
            }

            //Find Error
            //error = 0;
            for (int i = 0; i < layer3Count; i++) {
                error += (layer3Neurons[i] - expected[labels[shuffledNumbers[example]]][i]) * (layer3Neurons[i] - expected[labels[shuffledNumbers[example]]][i]);
            }

            //Find dL/dw3
            float deltaLayer3[layer3Count] = {};
            for (int i = 0; i < layer3Count; i++) {
                deltaLayer3[i] = layer3Neurons[i]*(1-layer3Neurons[i])*2*(layer3Neurons[i]-expected[labels[shuffledNumbers[example]]][i]);
                for (int n = 0; n < layer2Count; n++) {
                    layer3WeightGradients[i][n] = layer2Neurons[n]*deltaLayer3[i];
                }
            }
            float deltaLayer2[layer2Count] = {};
            //Find dL/dw2
            
            for (int i = 0; i < layer2Count; i++) {
                for (int n = 0; n < layer3Count; n++) {
                    deltaLayer2[i] += deltaLayer3[n] * layer3Weights[n][i];
                }
                for (int n = 0; n < layer1Count; n++) {
                    layer2WeightGradients[i][n] = layer1Neurons[n]*layer2Neurons[i]*(1-layer2Neurons[i])*deltaLayer2[i];
                }
            }
            //Find dL/dw2
            float deltaLayer1[layer1Count] = {};
            
            for (int i = 0; i < layer1Count; i++) {
                for (int n = 0; n < layer2Count; n++) {
                    deltaLayer1[i] += deltaLayer2[n] * layer2Weights[n][i];
                }
                for (int n = 0; n < inputLength; n++) {
                    layer1WeightGradients[i][n] = images[shuffledNumbers[example]][n]*layer1Neurons[i]*(1-layer1Neurons[i])*deltaLayer1[i];
                }
            }
        // Biases
            //Find dL/db3
            for (int i = 0; i < layer3Count; i++) {
                    layer3BiasGradients[i] = deltaLayer3[i];
            }
            //Find dL/db2
            for (int i = 0; i < layer2Count; i++) {
                    //layer2BiasGradients[i] = layer2Neurons[i]*(1-layer2Neurons[i])*deltaLayer2[i];
                    layer2BiasGradients[i] = deltaLayer2[i];
            }
            //Find dL/db1
            for (int i = 0; i < layer1Count; i++) {
                    //layer1BiasGradients[i] = layer1Neurons[i]*(1-layer1Neurons[i])*deltaLayer1[i];
                    layer1BiasGradients[i] = deltaLayer1[i];
            }

                    //Adjust Weights
            for (int i = 0; i < layer3Count; i++) {
                for (int n = 0; n < layer2Count; n++) {
                    layer3Weights[i][n] = layer3Weights[i][n] - learningRate*layer3WeightGradients[i][n];
                }
            }
            for (int i = 0; i < layer2Count; i++) {
                for (int n = 0; n < layer1Count; n++) {
                    layer2Weights[i][n] = layer2Weights[i][n] - learningRate*layer2WeightGradients[i][n];
                }
            }
            for (int i = 0; i < layer1Count; i++) {
                for (int n = 0; n < inputLength; n++) {
                    layer1Weights[i][n] = layer1Weights[i][n] - learningRate*layer1WeightGradients[i][n];
                }
            }

        //Adjust Biases
            for (int i = 0; i < layer3Count; i++) {
                    layer3Biases[i] = layer3Biases[i] - learningRate*layer3BiasGradients[i];
            }
            for (int i = 0; i < layer2Count; i++) {
                    layer2Biases[i] = layer2Biases[i] - learningRate*layer2BiasGradients[i];
            }
            for (int i = 0; i < layer1Count; i++) {
                    layer1Biases[i] = layer1Biases[i] - learningRate*layer1BiasGradients[i];
            }

        }
        error/=100;
        cout << "\nAvg Error\n";
        cout << error;
        cout << "\n";
    }
    cout << "\nFinal Error\n";
    cout << error;cout << "\n";
    float correct = 0.0;
    for (int example = 0; example < 100; example++) {
        //Compute layer 1
        for (int i = 0; i < layer1Count; i++) {
            layer1Neurons[i] = sig(z(inputLength, layer1Weights[i], layer1Biases[i], testImages[example]));
        }
        //Compute layer 2
        for (int i = 0; i < layer2Count; i++) {
            layer2Neurons[i] = sig(z(layer1Count, layer2Weights[i], layer2Biases[i], layer1Neurons));
        }
        //Compute layer 3
        for (int i = 0; i < layer3Count; i++) {
            layer3Neurons[i] = sig(z(layer2Count, layer3Weights[i], layer3Biases[i], layer2Neurons));
        }
        float high = 0;
        int highIndex = 0;

        for (int i = 0; i < layer3Count; i++) {
            if (layer3Neurons[i] > high) {high = layer3Neurons[i]; highIndex = i;}
        }
        if (highIndex == testLabels[example]) {correct++;}
    }
    cout << "\nAccuracy: \n";
    cout << 100*(correct/100) << "%";

    return 0;
}