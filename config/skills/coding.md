---
name: coding
description: writing or fixing code: scripts, functions, sites or projects
---
Follow these steps for code the owner asked for.

1. Structure it. Put the work in functions, or a class when there is state to keep.
Use no global variables for state. A script gets a main() function and an
`if __name__ == "__main__":` guard. Give each function one job, a docstring and type hints.

2. Keep it small and plain. Use the standard library when it can do the job. Handle the
errors the owner will really meet, such as a missing file or bad input, with a clear message.

3. Name what must be installed. List every package that is not in the standard library,
and the command to install it, such as `pip install requests`. Do not install anything
yourself.

4. Check your own work before you answer. When the code is a self-contained snippet with
no files, network or installs, run it once with python_execute on a small example. For
the project's own code, run run_test_suite. Fix what fails and run it again.

5. Say what was and was not tested. Name the check you ran and its result. If you could
not run it, say so plainly, and never claim code works when it was not run.

6. Save only when asked. When the owner asks you to save it, put it in a file or folder,
or names a file, write it with write_file and say where it went. Otherwise put the code in
the reply, even for a script or a whole program.
