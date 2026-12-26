SlimeVR SHARK Optional Custom SteamVR Driver
============================================

What this custom driver does
----------------------------
This optional patched build of SlimeVR's SteamVR (OpenVR) driver forwards
OpenVR device linear velocity (vx, vy, vz) and angular velocity (wx, wy, wz)
over the existing SteamVR-to-SlimeVR protobuf bridge. SHARK uses these
velocities to detect true optical update timestamps and cleanly distinguish
fresh optical frames from repeated poses.

Why it is optional
------------------
SHARK works out of the box with the stock SlimeVR SteamVR driver. Installing
this custom driver is completely optional and only improves optical-frame
timestamp detection for headset and controller tracking.

Windows Usage
-------------
1. Close SteamVR completely (vrserver.exe must not be running).
2. Run Install_Custom_Driver.cmd (right-click -> Run as administrator if
   SteamVR is installed under C:\Program Files (x86)\).
   - Auto-detects your SteamVR SlimeVR driver folder via SteamVR
     openvrpaths.vrpath, Steam libraryfolders.vdf, and the default SteamVR
     location (or prompts for the folder path if installed elsewhere).
   - You can also pass a driver folder path as an argument:
       Install_Custom_Driver.cmd "D:\SteamLibrary\steamapps\common\SteamVR\drivers\slimevr\bin\win64"
   - Verifies the SHA-256 checksum of driver_slimevr.dll before and after copy.
   - Saves a one-time backup of your stock DLL as driver_slimevr.dll.stock_backup
     (never overwritten on re-runs).
3. To revert to the original stock driver at any time:
   - Close SteamVR completely.
   - Run Restore_Original_Driver.cmd.
   - It verifies the backup checksum, restores the exact original stock DLL,
     and cleans up the temporary backup and installed_driver_path.txt marker.

Linux Usage
-----------
1. Close SteamVR completely (vrserver must not be running).
2. From inside the custom_driver directory, run:
     ./install_custom_driver.sh
   - Auto-detects driver_slimevr.so via openvrpaths.vrpath (native and Flatpak
     Steam) and Steam libraryfolders.vdf, or pass a folder path as argument 1.
   - Verifies driver_slimevr.so against driver_slimevr.so.sha256 before and
     after copy, and preserves driver_slimevr.so.stock_backup on first install.
3. To revert to the original stock driver at any time:
   - Close SteamVR completely.
   - Run:
       ./restore_original_driver.sh

Upstream Source & Patch
-----------------------
Built from https://github.com/SlimeVR/SlimeVR-OpenVR-Driver at commit:
  dcc0f56bcb2a3196d6f92b1ed1d029faa425b931 (dcc0f56)

SlimeVR-OpenVR-Driver is dual-licensed under MIT and Apache-2.0 (see repository
LICENSE-MIT / LICENSE-APACHE).

See UPSTREAM_COMMIT.txt and slimevr_openvr_driver_vel_timestamps.patch for the
exact 26-line source diff applied on top of that commit.
