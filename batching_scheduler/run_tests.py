import unittest
import os

def main():
    """
    Runs all tests in the 'tests' directory.
    """
    # Discover and run all tests
    loader = unittest.TestLoader()
    start_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'tests'))
    suite = loader.discover(start_dir)

    runner = unittest.TextTestRunner()
    runner.run(suite)

if __name__ == '__main__':
    main()
