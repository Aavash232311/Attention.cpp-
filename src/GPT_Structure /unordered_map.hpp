//
// Created by avash on 11/17/26.
//

#ifndef CHARACTER_TRANSFORMER_UNORDERED_MAP_H
#define CHARACTER_TRANSFORMER_UNORDERED_MAP_H


#include <list>
#include <functional>


using namespace std;

template <typename T, typename U>
class Node {

public:
    T key;
    U value;
    int hash;

    Node(T key, U value, int hash) {
        this->key = key;
        this->value = std::move(value);
        this->hash = hash;
    };
};


template <typename T, typename U>
class OrderedDict {
    public:
    int capacity;
    int entries = 0;
    const float LOAD_FACTOR = 0.75f;
    // array of ll which holds the node.
    // (bucket)
    list<Node<T,U>*> *mapArray = nullptr;
    // keeps track of the order globally
    list<Node<T,U>*> *bucket = nullptr;

    explicit OrderedDict(int capacity = 4);
    ~OrderedDict();
    OrderedDict(const OrderedDict &) = delete;
    OrderedDict &operator=(const OrderedDict &) = delete;

    void put(T key, U value);
    U& get(T key);
    void printNode(Node<T,U>* node);
    void printMap();

private:
    void resize();
};


#endif //CHARACTER_TRANSFORMER_UNORDERED_MAP_H
