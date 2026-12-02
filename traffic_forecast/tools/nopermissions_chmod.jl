# Windows fix: ignore chmod errors of the kind EINVAL ("invalid argument").
#
# Julia 1.10's chmod on Windows rewrites the file's access-control list (ACL).
# On some drives (exFAT/FAT32, but also seen on an NTFS D:) this fails with
# EINVAL, and Pkg then cannot unpack packages and artifacts. The permissions do
# not matter here, so this file redefines Base's chmod to skip exactly that
# error. Every other error is still thrown, and where chmod works nothing changes.
#
# setup.sh and run.sh load it on Windows with `julia -L tools/nopermissions_chmod.jl`.
# Julia's precompile workers do not load it. The body is Base.Filesystem.chmod
# from Julia 1.10 (base/file.jl), except for the EINVAL test.
if Sys.iswindows()
    @eval Base.Filesystem function chmod(path::AbstractString, mode::Integer; recursive::Bool=false)
        err = ccall(:jl_fs_chmod, Int32, (Cstring, Cint), path, mode)
        if err < 0 && err != Base.UV_EINVAL
            Base.uv_error("chmod($(repr(path)), 0o$(string(mode, base=8)))", err)
        end
        if recursive && isdir(path)
            for p in readdir(path)
                if !islink(joinpath(path, p))
                    chmod(joinpath(path, p), mode, recursive=true)
                end
            end
        end
        path
    end
end
