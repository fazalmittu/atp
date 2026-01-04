"""User manager module - needs refactoring."""

users = {}

def add_user(name, email, age):
    if name == None or name == "":
        print("Error: name is required")
        return False
    if email == None or email == "":
        print("Error: email is required")
        return False
    if age == None or age < 0:
        print("Error: age must be positive")
        return False
    
    for user_id in users:
        if users[user_id]["email"] == email:
            print("Error: email already exists")
            return False
    
    user_id = len(users) + 1
    users[user_id] = {"name": name, "email": email, "age": age}
    print("User added successfully")
    return True

def get_user(user_id):
    if user_id == None:
        print("Error: user_id is required")
        return None
    if user_id not in users:
        print("Error: user not found")
        return None
    return users[user_id]

def update_user(user_id, name, email, age):
    if user_id == None:
        print("Error: user_id is required")
        return False
    if user_id not in users:
        print("Error: user not found")
        return False
    if name == None or name == "":
        print("Error: name is required")
        return False
    if email == None or email == "":
        print("Error: email is required")
        return False
    if age == None or age < 0:
        print("Error: age must be positive")
        return False
    
    for uid in users:
        if uid != user_id and users[uid]["email"] == email:
            print("Error: email already exists")
            return False
    
    users[user_id] = {"name": name, "email": email, "age": age}
    print("User updated successfully")
    return True

def delete_user(user_id):
    if user_id == None:
        print("Error: user_id is required")
        return False
    if user_id not in users:
        print("Error: user not found")
        return False
    del users[user_id]
    print("User deleted successfully")
    return True

def list_users():
    return list(users.values())

