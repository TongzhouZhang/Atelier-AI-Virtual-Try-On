import requests
import subprocess
import json

# 动态获取 Windows IP
def get_windows_host_ip():
    try:
        ip = subprocess.check_output("ip route show | grep default | awk '{print $3}'", shell=True).decode('utf-8').strip()
        if ip: return ip
    except Exception:
        pass
    return "127.0.0.1"

win_ip = get_windows_host_ip()
url = f"http://{win_ip}:57281/mcp"
print(f"测试连接: {url}")

# 测试 1：试试手动发一个最简单的请求
payload = {
    "jsonrpc": "2.0", "id": 1, "method": "tools/list"
}
try:
    resp = requests.post(url, json=payload, timeout=5)
    print("✅ 基础网络通畅，返回结果:", resp.text)
except Exception as e:
    print("❌ 基础连接失败:", e)

# 测试 2：直接用代码里的格式发打开模特的请求
avatar_path = "C:/Users/Public/Documents/Style3D/Asset_2.5/Avatar_V4/Male/Male.savt"
payload2 = {
    "jsonrpc": "2.0", "id": 2, "method": "tools/call",
    "params": {"name": "CallApi", "arguments": {"method": "Avatar.Open", "data": {"file": {"path": avatar_path}}}}
}
try:
    resp = requests.post(url, json=payload2, timeout=10)
    print("✅ 打开模特请求返回结果:", resp.text)
except Exception as e:
    print("❌ 打开模特报错了！错误信息:", e)