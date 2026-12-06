//
// Created by avash on 11/17/26.
//

#include "unordered_map.hpp"
#include <type_traits>
#include <iostream>
#include "../include/tensor.hpp"
#include <memory>
#include "../forward/layer_norm.hpp"
#include "../forward/linear.hpp"

template <typename T, typename U>
OrderedDict<T, U>::OrderedDict(const int capacity) : capacity(capacity) {
    this->mapArray = new list<Node<T, U> *>[capacity];
    this->bucket = new list<Node<T, U>*>;
}


template <typename T, typename U>
OrderedDict<T, U>::~OrderedDict() {
    for (auto *node : *bucket) {
        delete node;
    }
    delete[] this->mapArray;
    delete this->bucket;
}

template <typename T, typename U>
void OrderedDict<T, U>::put(T key, U value) {
    const int h = hash<T>{}(key);
    const int index = ((h % capacity) + capacity) % capacity;
    auto* newNode = new Node<T,U>(key, std::move(value), h);

    mapArray[index].push_back(newNode);
    bucket->push_back(newNode);
    entries++;

    if (static_cast<float>(entries) / capacity > LOAD_FACTOR) {
        resize();
    }
}

template <typename V>
static const V& printable(const V& v) { return v; }

template <typename V, typename D>
static const V* printable(const std::unique_ptr<V, D>& p) { return p.get(); }

template<typename T, typename U>
void OrderedDict<T, U>::printNode(Node<T, U> *node) {
    if (node == nullptr) {
        throw runtime_error("invalid key");
    }
    cout << "Key: " << node->key << " Value: " << printable(node->value) << " Hash: " << node->hash << endl;
}

template<typename T, typename U>
void OrderedDict<T, U>::resize() {
    const size_t oldCapacity = this->capacity;
    list<Node<T,U>*>* cpy = mapArray;
    capacity *= 2;
    mapArray = new list<Node<T,U>*>[capacity];

    for (size_t i = 0; i < oldCapacity; ++i) {
        auto currList = cpy[i];
        if (currList.empty()) continue;

        // if the list is empty then we ignore that.
        // if the list is not empty then we copy that part.
        // if the map is smaller and we want to resize the operation is faster but more frequent.
        // if the map is larger and we want to resize the operation is slower.
        for (Node<T,U>* node : currList) {
            const int h = node->hash;
            const int index = ((h % capacity) + capacity) % capacity;
            mapArray[index].push_front(node);

        }
    }

    delete[] cpy;
}

template <typename T, typename U>
void OrderedDict<T, U>::printMap() {
    for (Node<T,U>* node : *bucket) {
        printNode(node);
    }
}


template <typename T, typename U>
U& OrderedDict<T, U>::get(T key) {
    const int h = hash<T>{}(key);
    const int index = ((h % capacity) + capacity) % capacity;

    list<Node<T, U>*>& bucketList = this->mapArray[index];
    if (bucketList.empty()) {
        throw runtime_error("invalid key: " + key);
    }

    // if the list is not empty then
    // in terms of hash collision the complexity is O(N)
    // if there is no hash collision then complexity is O(1)
    for (Node<T,U>* node : bucketList) {
        if (node->key == key) {
            return node->value;
        }
    }
    throw runtime_error("invalid key: " + key);
}

template class OrderedDict<std::string, int>;
template class OrderedDict<std::string, Tensor<float>*>;
template class OrderedDict<std::string, Tensor<int>*>;

template class OrderedDict<std::string, std::unique_ptr<Tensor<float>>>;
template class OrderedDict<std::string, std::unique_ptr<Tensor<int>>>;

template class OrderedDict<std::string, std::unique_ptr<Linear<float>>>;

template class OrderedDict<std::string, std::unique_ptr<LayerNorm<float>>>;
