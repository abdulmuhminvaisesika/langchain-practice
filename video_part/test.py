# import inspect
# from atlassian import Confluence, Jira

# # List of key classes to inspect
# classes = [Confluence]

# for cls in classes:
#     print(f"\n{'='*60}")
#     print(f"Public functions in class: {cls.__name__}")
#     print(f"{'='*60}")
#     for name, method in inspect.getmembers(cls, predicate=inspect.isfunction):
#         if not name.startswith('_'):  # Skip private/internal methods
#             doc = inspect.getdoc(method) or "No description available."
#             print(f"\nFunction: {name}")
#             print(f"Description: {doc}")



