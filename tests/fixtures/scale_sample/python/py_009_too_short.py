"""Scratch pad kept around while checking that the filesystem walks work.

This module exists only so the shell has something tiny to import; it is not
meant to be vendored anywhere. It is deliberately padded with prose so that its
byte size stays above the size floor and the short-code rule is the only one
that can possibly fire.
"""
import os

print(os.getcwd())
