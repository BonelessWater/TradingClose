#include <Eigen/Dense>
#include <iostream>
#include <random>
#include <cmath>
#include <vector>
#include <arrow/api.h>
#include <arrow/csv/api.h>
#include <arrow/io/api.h>

using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;

// ====== ACTIVATION FUNCTIONS ======
Matrix relu(const Matrix& x) {
    return x.cwiseMax(0.0);
}

Matrix relu_derivative(const Matrix& x) {
    return (x.array() > 0.0).cast<double>();
}

Matrix softmax(const Matrix& x) {
    Matrix exp_x = (x.rowwise() - x.colwise().maxCoeff()).array().exp();
    return exp_x.array().rowwise() / exp_x.rowwise().sum().array();
}

Matrix tanh_activation(const Matrix& x) {
    return x.array().tanh();
}

Matrix tanh_derivative(const Matrix& x) {
    Matrix tanh_x = x.array().tanh();
    return 1.0 - tanh_x.array().square();
}

// ====== ATTENTION HEAD ======
class AttentionHead {
public:
    int d_model;      // Input dimension
    int d_k;          // Key/Query dimension
    
    Matrix W_q;       // Query weights
    Matrix W_k;       // Key weights
    Matrix W_v;       // Value weights
    
    // For backprop
    Matrix last_input;
    Matrix last_Q, last_K, last_V;
    Matrix last_attention_weights;
    Matrix last_output;
    
    AttentionHead(int d_model, int d_k) : d_model(d_model), d_k(d_k) {
        // Xavier initialization
        std::random_device rd;
        std::mt19937 gen(rd());
        double std_dev = std::sqrt(2.0 / (d_model + d_k));
        std::normal_distribution<> dist(0.0, std_dev);
        
        W_q = Matrix::NullaryExpr(d_k, d_model, 
            [&]() { return dist(gen); });
        W_k = Matrix::NullaryExpr(d_k, d_model, 
            [&]() { return dist(gen); });
        W_v = Matrix::NullaryExpr(d_k, d_model, 
            [&]() { return dist(gen); });
    }
    
    // Forward pass: X is (sequence_length x d_model)
    Matrix forward(const Matrix& X) {
        last_input = X;
        
        // Q, K, V = X @ W_q^T, X @ W_k^T, X @ W_v^T
        // Shape: (seq_len x d_k)
        last_Q = X * W_q.transpose();
        last_K = X * W_k.transpose();
        last_V = X * W_v.transpose();
        
        // Attention scores: Q @ K^T / sqrt(d_k)
        // Shape: (seq_len x seq_len)
        Matrix scores = (last_Q * last_K.transpose()) / std::sqrt(d_k);
        
        // Softmax to get attention weights
        last_attention_weights = softmax(scores);
        
        // Weighted sum of values: Attention @ V
        // Shape: (seq_len x d_k)
        last_output = last_attention_weights * last_V;
        
        return last_output;
    }
    
    // Backward pass
    std::tuple<Matrix, Matrix, Matrix, Matrix> backward(const Matrix& grad_output, double learning_rate) {
        int seq_len = last_input.rows();
        
        // Gradient through weighted sum
        Matrix grad_attention = grad_output * last_V.transpose();  // (seq_len x seq_len)
        Matrix grad_V = last_attention_weights.transpose() * grad_output;  // (seq_len x d_k)
        
        // Gradient through softmax (simplified)
        Matrix grad_scores = grad_attention.array() * last_attention_weights.array();
        grad_scores = grad_scores.rowwise() - 
            (grad_scores.array() * last_attention_weights.array()).rowwise().sum();
        grad_scores /= std::sqrt(d_k);
        
        // Gradient through Q @ K^T
        Matrix grad_Q = grad_scores * last_K;  // (seq_len x d_k)
        Matrix grad_K = grad_scores.transpose() * last_Q;  // (seq_len x d_k)
        
        // Gradient w.r.t weights
        Matrix grad_W_q = grad_Q.transpose() * last_input;  // (d_k x d_model)
        Matrix grad_W_k = grad_K.transpose() * last_input;
        Matrix grad_W_v = grad_V.transpose() * last_input;
        
        // Update weights
        W_q -= learning_rate * grad_W_q;
        W_k -= learning_rate * grad_W_k;
        W_v -= learning_rate * grad_W_v;
        
        // Gradient w.r.t input
        Matrix grad_input = grad_Q * W_q + grad_K * W_k + grad_V * W_v;
        
        return {grad_input, grad_W_q, grad_W_k, grad_W_v};
    }
};

// ====== SIMPLE FEEDFORWARD LAYER ======
class LinearLayer {
public:
    Matrix W;
    Vector b;
    Matrix last_input;
    
    LinearLayer(int input_dim, int output_dim) {
        std::random_device rd;
        std::mt19937 gen(rd());
        double std_dev = std::sqrt(2.0 / input_dim);
        std::normal_distribution<> dist(0.0, std_dev);
                W = Matrix::NullaryExpr(output_dim, input_dim, 
            [&]() { return dist(gen); });
        b = Vector::Zero(output_dim);
    }
    
    Matrix forward(const Matrix& X) {
        last_input = X;
        return (X * W.transpose()).rowwise() + b.transpose();
    }
    
    Matrix backward(const Matrix& grad_output, double learning_rate) {
        Matrix grad_W = grad_output.transpose() * last_input;
        Vector grad_b = grad_output.colwise().sum();
        
        W -= learning_rate * grad_W;
        b -= learning_rate * grad_b;
        
        return grad_output * W;
    }
};