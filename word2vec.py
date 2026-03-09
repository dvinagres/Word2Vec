import pandas as pd
import numpy as np

"""
READING FILES & CLEANING SPACES
Dataset can be found here: https://www.kaggle.com/datasets/rtatman/blog-authorship-corpus?select=blogtext.csv
"""
text = pd.read_csv("text.csv")

text_col = text['text'][0:25]

corpus = []
for i in range(len(text_col)):
    words = text_col[i].lower().split(" ")
    for word in words:
        if word != "":
            corpus.append(word)
vocab = list(set(corpus))

v_length = len(vocab)

word_index = {}
index_word = {}
for i in range(v_length):
    word_index[vocab[i]] = i

for i in range(v_length):
    index_word[i] = vocab[i]

"""
PREPARING DATA
"""
window = 1

X = []
Y = []

for i in range(len(corpus)):
    pair1 = corpus[i]
    pair1_idx = word_index[pair1]

    input_onehot = np.zeros(v_length)
    input_onehot[pair1_idx] = 1.0

    if i - window < 0:
        start = 0
    else:
        start = i - window

    if i + window > len(corpus):
        end = len(corpus)
    else:
        end = i + window 

    for j in range(start, end):
        if i != j:
            pair2 = corpus[j]
            pair2_idx = word_index[pair2]

            context_onehot = np.zeros(v_length)
            context_onehot[pair2_idx] = 1.0

            X.append(input_onehot)
            Y.append(context_onehot)

X = np.array(X)
Y = np.array(Y)

"""
HELPER FUNCTIONS
"""
def softmax(z):
    shift_z = z - np.max(z, axis=1, keepdims=True)
    return np.exp(shift_z) / np.sum(np.exp(shift_z), axis=1, keepdims=True)

def cross_entropy(real, pred):
    return -np.sum(real * np.log(pred + 1e-9))

"""
DERIVATIVES
"""
def d_z(real, pred):
    return pred - real

def d_w(e_mat_mul, dz):
    return np.dot(e_mat_mul.T, dz)

def d_b(dz):
    return np.sum(dz, axis=0)

def d_E_mat_mul(w, dz):
    return np.dot(dz, w.T)

def d_E(one_hot, dematmul):
    return np.dot(one_hot.T, dematmul)

"""
TRAINING LOOP
"""
e_size = 50
E_mat = np.random.rand(len(vocab), e_size)
w_1 = np.random.rand(e_size, len(vocab))
b_1 = np.random.rand(len(vocab))

learning_rate = 0.3

for i in range(50):
    E_mat_mul = np.dot(X, E_mat)
    z = np.dot(E_mat_mul, w_1) + b_1
    pred = softmax(z)
    
    print("EPOCH", i, ":", "Loss =", cross_entropy(Y, pred) / X.shape[0])

    dz = d_z(Y, pred)
    dw = d_w(E_mat_mul, dz) / X.shape[0]
    db = d_b(dz) / X.shape[0]
    dematmul = d_E_mat_mul(w_1, dz)
    de = d_E(X, dematmul) / X.shape[0]
    
    w_1 = w_1 - (learning_rate * dw)
    b_1 = b_1 - (learning_rate * db)
    E_mat = E_mat - (learning_rate * de)

"""
TEST
"""
idx = 100
test = index_word[idx]
test_vector = E_mat[idx:idx+1]

z = np.dot(test_vector, w_1) + b_1
p = softmax(z)

pred = np.argmax(p)

print(test, "->", index_word[pred])










    


















