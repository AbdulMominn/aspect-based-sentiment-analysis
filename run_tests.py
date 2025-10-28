import unittest
import sys
from io import StringIO


def run_tests():

    print("\n" + "=" * 70)
    print("           RUNNING ABSA UNIT TESTS")
    print("=" * 70 + "\n")

    # Discover and run tests
    loader = unittest.TestLoader()
    start_dir = 'tests'
    suite = loader.discover(start_dir, pattern='test_*.py')

    # Run with verbose output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Print summary
    print("\n" + "=" * 70)
    print("                    TEST SUMMARY")
    print("=" * 70)
    print(f"Total Tests Run:  {result.testsRun}")
    print(f"Successes:        {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures:         {len(result.failures)}")
    print(f"Errors:           {len(result.errors)}")

    if result.wasSuccessful():
        print("\nSTATUS: [PASS] ALL TESTS PASSED!")
        print("=" * 70 + "\n")
        return 0
    else:
        print("\nSTATUS: [FAIL] SOME TESTS FAILED")

        if result.failures:
            print("\n" + "-" * 70)
            print("FAILURES:")
            print("-" * 70)
            for test, traceback in result.failures:
                print(f"\n{test}:")
                print(traceback)

        if result.errors:
            print("\n" + "-" * 70)
            print("ERRORS:")
            print("-" * 70)
            for test, traceback in result.errors:
                print(f"\n{test}:")
                print(traceback)

        print("=" * 70 + "\n")
        return 1


if __name__ == '__main__':
    exit_code = run_tests()
    sys.exit(exit_code)
