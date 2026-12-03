"use strict";

const express = require("express");

const routes = [
  { path: "/health", handler: healthCheck },
  { path: "/users", handler: listUsers },
  { path: "/orders, handler: listOrders },
];
